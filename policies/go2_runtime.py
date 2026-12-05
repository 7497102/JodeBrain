#!/usr/bin/env python3
"""The deployment loop. No Isaac, no rsl_rl, no MuJoCo, no torch.

THIS FILE IS THE DEPLOYMENT DELIVERABLE. Everything the robot needs to
run the policy trained in this project, in one file, with onnxruntime and
numpy as its only imports. If it imported isaaclab it would be a simulator
script wearing a deployment costume, so `selftest()` asserts those modules
are ABSENT from sys.modules after a full control step.

THE FIVE THINGS THAT HAVE TO BE RIGHT, and each is a way to ship a robot
that twitches instead of walks:

1. JOINT ORDER. MuJoCo/URDF order is FL, FR, RL, RR by limb; Isaac sorts
   alphabetically, which interleaves the joints: all four hips, then all four
   thighs, then all four calves. Feeding the policy limb-major input is the
   single most likely deployment bug and it produces a robot that looks
   drunk rather than broken. the policy-transfer study measured this.

2. THE OBSERVATION LAYOUT. 48 numbers in a fixed order, and three of the
   blocks are in the BODY frame, not the world frame. An IMU gives you world
   frame; you have to rotate.

3. THE ACTION IS AN OFFSET, not a target. target = default + 0.25 * action.
   Treating the network output as a joint angle directly commands ~1 rad
   errors and the robot falls immediately.

4. THE PREVIOUS ACTION is part of the observation. Forgetting to feed it
   back gives the policy a permanently zeroed block and a gait that never
   settles.

5. THE RATE. 50 Hz control, whatever the sensor rate is. The policy was
   trained with a 20 ms step and its notion of velocity is calibrated to it.

Run the self-test: python3 deploy/go2_runtime.py --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "policy" / "go2_policy.onnx"

CONTROL_HZ = 50.0
DT = 1.0 / CONTROL_HZ
ACTION_SCALE = 0.25
KP, KV = 25.0, 0.5
OBS_DIM = 48
N_JOINTS = 12

# ---- JOINT ORDER. Isaac sorts joint names alphabetically, which for the Go2
# interleaves the limbs. This is the order the POLICY expects.
ISAAC_ORDER = (
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
)
# The order a URDF / MuJoCo / the real SDK gives you: limb by limb.
ROBOT_ORDER = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
ROBOT_TO_ISAAC = np.array([ROBOT_ORDER.index(n) for n in ISAAC_ORDER])
ISAAC_TO_ROBOT = np.argsort(ROBOT_TO_ISAAC)

# ---- THE DEFAULT POSE. UNITREE_GO2_CFG.init_state.joint_pos gives these as
# REGEX PATTERNS, not a flat list:
#     .*L_hip_joint  0.1    .*R_hip_joint -0.1
#     F[L,R]_thigh_joint 0.8   R[L,R]_thigh_joint 1.0
#     .*_calf_joint -1.5
# Building the array by applying those rules to ISAAC_ORDER, rather than
# transcribing twelve numbers, means a reordered joint list cannot silently
# pair a joint with the wrong default. Asserted against the config's own
# values in selftest().
def _default_for(name: str) -> float:
    if name.endswith("_hip_joint"):
        return 0.1 if name[1] == "L" else -0.1
    if name.endswith("_thigh_joint"):
        return 0.8 if name[0] == "F" else 1.0
    if name.endswith("_calf_joint"):
        return -1.5
    raise KeyError(name)


DEFAULT_ISAAC = np.array([_default_for(n) for n in ISAAC_ORDER],
                         dtype=np.float32)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Rotation matrix from a (w, x, y, z) quaternion.

    Written out rather than imported, because scipy is another dependency to
    justify on an arm board for nine multiplies.
    """
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


class Go2Policy:
    """Stateful controller: observation in robot order, torques out."""

    def __init__(self, policy_path: Path = POLICY):
        import onnxruntime as ort
        assert policy_path.exists(), (
            f"missing {policy_path}; run src/deployment/export_policy.py")
        self.sess = ort.InferenceSession(
            str(policy_path), providers=["CPUExecutionProvider"])
        shape = self.sess.get_inputs()[0].shape
        assert shape[-1] == OBS_DIM, (shape, OBS_DIM)
        self.prev_action = np.zeros(N_JOINTS, dtype=np.float32)

    def observe(self, *, quat, ang_vel_world, lin_vel_world,
                joint_pos_robot, joint_vel_robot, command) -> np.ndarray:
        """Assemble the 48-vector the policy was trained on.

        Takes WORLD-frame IMU quantities, because that is what an IMU gives
        you, and rotates them here. Takes joint arrays in ROBOT order and
        permutes them here. Both conversions are the caller's most likely
        mistake, so the runtime owns them rather than trusting the caller.
        """
        R = quat_to_rot(np.asarray(quat, dtype=np.float32))
        lin_b = R.T @ np.asarray(lin_vel_world, dtype=np.float32)
        ang_b = R.T @ np.asarray(ang_vel_world, dtype=np.float32)
        grav_b = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)

        qp = np.asarray(joint_pos_robot, dtype=np.float32)[ROBOT_TO_ISAAC]
        qv = np.asarray(joint_vel_robot, dtype=np.float32)[ROBOT_TO_ISAAC]

        obs = np.concatenate([
            lin_b, ang_b, grav_b,
            np.asarray(command, dtype=np.float32),
            qp - DEFAULT_ISAAC,
            qv,
            self.prev_action,
        ]).astype(np.float32)
        assert obs.shape == (OBS_DIM,), obs.shape
        return obs

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Run the policy. Returns the joint TARGETS in robot order."""
        a = self.sess.run(["action"], {"obs": obs[None]})[0][0]
        self.prev_action = a.astype(np.float32)
        # THE ACTION IS AN OFFSET FROM THE DEFAULT POSE, scaled.
        target_isaac = DEFAULT_ISAAC + ACTION_SCALE * a
        return target_isaac[ISAAC_TO_ROBOT]

    def torques(self, target_robot, joint_pos_robot, joint_vel_robot):
        """PD to torque, in robot order. The robot's own SDK may do this for
        you; if it takes position targets, send `target_robot` and skip it."""
        return (KP * (np.asarray(target_robot) - np.asarray(joint_pos_robot))
                - KV * np.asarray(joint_vel_robot))

    def step(self, **sensors) -> np.ndarray:
        obs = self.observe(**sensors)
        return self.act(obs)


def selftest() -> dict:
    """Prove the five things, including the absence of the simulator."""
    results = {}

    # 1. THE PERMUTATION MUST BE A BIJECTION, and must actually differ from
    # identity, or the whole joint-order warning is theatre.
    assert sorted(ROBOT_TO_ISAAC.tolist()) == list(range(N_JOINTS))
    assert not np.array_equal(ROBOT_TO_ISAAC, np.arange(N_JOINTS)), (
        "if the orders matched there would be nothing to warn about")
    rt = np.arange(N_JOINTS)[ROBOT_TO_ISAAC][ISAAC_TO_ROBOT]
    assert np.array_equal(rt, np.arange(N_JOINTS)), rt
    results["permutation"] = ROBOT_TO_ISAAC.tolist()
    results["is_identity"] = False

    # 1b. THE DEFAULT POSE must match UNITREE_GO2_CFG, checked against the
    # values read off the config (hips +/-0.1, front thighs 0.8, rear 1.0,
    # calves -1.5) rather than against itself.
    want = {"FL_hip_joint": 0.1, "FR_hip_joint": -0.1,
            "RL_hip_joint": 0.1, "RR_hip_joint": -0.1,
            "FL_thigh_joint": 0.8, "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 1.0, "RR_thigh_joint": 1.0,
            "FL_calf_joint": -1.5, "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5, "RR_calf_joint": -1.5}
    for i, n in enumerate(ISAAC_ORDER):
        # float32 tolerance: 0.1 is not exactly representable, so 1e-9 is the
        # wrong bar and fired on a correct value.
        assert abs(float(DEFAULT_ISAAC[i]) - want[n]) < 1e-6, (n, DEFAULT_ISAAC[i])
    results["default_pose_isaac"] = [float(v) for v in DEFAULT_ISAAC]
    results["gains"] = {"kp": KP, "kv": KV}

    # 2. THE ROTATION. A level robot must see gravity as (0, 0, -1); a robot
    # pitched 90 degrees nose-down must see it along its own +x.
    level = quat_to_rot(np.array([1.0, 0, 0, 0]))
    g_level = level.T @ np.array([0, 0, -1.0])
    assert np.allclose(g_level, [0, 0, -1], atol=1e-6), g_level
    s = 2 ** -0.5
    pitched = quat_to_rot(np.array([s, 0.0, s, 0.0]))   # +90 deg about y
    g_pitch = pitched.T @ np.array([0, 0, -1.0])
    assert abs(g_pitch[0] - 1.0) < 1e-5, g_pitch
    results["gravity_level"] = [float(v) for v in g_level]
    results["gravity_pitched_90"] = [float(v) for v in g_pitch]

    pol = Go2Policy()

    # 3. THE ACTION IS AN OFFSET. At the default pose with zero command the
    # targets must sit NEAR the default, and the offset must be bounded by
    # the action scale, because tanh-free outputs are not bounded a priori.
    sens = dict(quat=[1.0, 0, 0, 0], ang_vel_world=[0, 0, 0],
                lin_vel_world=[0, 0, 0],
                joint_pos_robot=DEFAULT_ISAAC[ISAAC_TO_ROBOT],
                joint_vel_robot=np.zeros(N_JOINTS),
                command=[0.0, 0.0, 0.0])
    pol.prev_action[:] = 0.0
    tgt = pol.step(**sens)
    dev = np.abs(tgt - DEFAULT_ISAAC[ISAAC_TO_ROBOT])
    results["max_target_offset_rad"] = float(dev.max())
    assert dev.max() < 1.0, dev.max()

    # 4. THE PREVIOUS ACTION MUST BE FED BACK. Two identical sensor inputs
    # must give DIFFERENT outputs, because the second one carries the first
    # one's action. If they match, the feedback is broken.
    pol.prev_action[:] = 0.0
    first = pol.step(**sens).copy()
    second = pol.step(**sens).copy()
    results["prev_action_changes_output"] = bool(
        not np.allclose(first, second, atol=1e-7))
    results["first_to_second_delta_rad"] = float(np.abs(second - first).max())
    assert results["prev_action_changes_output"], (
        "the previous action is not reaching the observation")

    # 5. NO SIMULATOR. This is the claim that makes the file a deployment
    # artifact, so it is asserted after a full step has run.
    banned = [m for m in ("isaaclab", "isaacsim", "omni", "rsl_rl",
                          "mujoco", "torch", "gymnasium")
              if m in sys.modules]
    results["banned_modules_loaded"] = banned
    assert not banned, banned

    # AND THE RATE BUDGET: a control step must fit in 20 ms with room to
    # spare, measured as a minimum to stay honest under load.
    best = float("inf")
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(200):
            pol.step(**sens)
        best = min(best, (time.perf_counter() - t0) / 200 * 1000)
    results["step_ms"] = best
    results["pct_of_control_period"] = best / (DT * 1000) * 100
    assert best < DT * 1000 * 0.25, (best, DT * 1000)

    results["control_hz"] = CONTROL_HZ
    results["imports"] = ["numpy", "onnxruntime"]
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        r = selftest()
        out = ROOT / "results" / "deployment"
        out.mkdir(parents=True, exist_ok=True)
        (out / "runtime_selftest.json").write_text(json.dumps(r, indent=2))
        print("joint permutation robot->isaac:", r["permutation"])
        print("gravity, level:  ", r["gravity_level"])
        print("gravity, +90 deg pitch:", [round(v, 4) for v in r["gravity_pitched_90"]])
        print(f"max target offset from default: "
              f"{r['max_target_offset_rad']:.4f} rad")
        print(f"prev_action feedback live: {r['prev_action_changes_output']}"
              f"  (delta {r['first_to_second_delta_rad']:.4f} rad)")
        print(f"banned modules loaded: {r['banned_modules_loaded'] or 'NONE'}")
        print(f"step {r['step_ms']:.3f} ms = "
              f"{r['pct_of_control_period']:.2f}% of the 20 ms period")
    else:
        ap.error("nothing to do; pass --selftest (there is no robot attached)")
