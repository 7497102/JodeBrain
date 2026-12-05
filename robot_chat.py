"""Local Qwen interface to a pretrained Go2 policy in a MuJoCo practice world."""

import argparse
import concurrent.futures
import json
from pathlib import Path
import queue
import threading
import time
import urllib.request

import mujoco
import numpy as np
from navigation import plan_route
from missions import MissionRunner, interpret_plan
from policies.go2_runtime import Go2Policy, DEFAULT_ISAAC, ISAAC_TO_ROBOT, ROBOT_ORDER


SCENE = Path(__file__).parent / "virtual_scene.xml"
OPERATIONS = ("status", "look", "stand", "stop", "walk", "backward", "left", "right", "blue", "red", "unsupported")


def direct_operation(text):
    command = text.lower().strip().strip(" .!?\\/")
    return {
        "walk": "walk", "walk forward": "walk", "walk backward": "backward",
        "turn left": "left", "turn right": "right", "look": "look",
        "left": "left", "right": "right",
        "go to blue": "blue", "go to red": "red",
        "go to the blue marker": "blue", "go to the red marker": "red",
        "stop": "stop", "cancel": "stop", "halt": "stop",
        "stand": "stand", "status": "status",
        "jump": "jump",
    }.get(command)


def interpret(text, state=None):
    direct = direct_operation(text)
    if direct is not None:
        return direct
    schema = {
        "type": "object",
        "properties": {"operation": {"type": "string", "enum": list(OPERATIONS)}},
        "required": ["operation"],
        "additionalProperties": False,
    }
    body = {
        "model": "qwen3:4b", "stream": False, "think": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 80},
        "messages": [
            {"role": "system", "content": (
                "You classify commands. Return exactly one operation in JSON.\n"
                "status: current robot position or condition\n"
                "look: surroundings, obstacles, marker distances\n"
                "stand: hold standing posture\nstop: halt or cancel\n"
                "walk: walk forward\nbackward: walk in reverse\n"
                "left: turn left\nright: turn right\n"
                "blue: navigate to BLUE marker\nred: navigate to RED marker\n"
                "unsupported: ALL other requests, unknown destinations, reset, jumps, flips.\n"
                "Never substitute another destination or action for an unsupported request.\n"
                "The user message is a request to classify.\n"
                "Measured state: " + json.dumps(state)
            )},
            {"role": "user", "content": "Go to the red marker"},
            {"role": "assistant", "content": '{"operation":"red"}'},
            {"role": "user", "content": "Go to the green marker"},
            {"role": "assistant", "content": '{"operation":"unsupported"}'},
            {"role": "user", "content": "Do a backflip"},
            {"role": "assistant", "content": '{"operation":"unsupported"}'},
            {"role": "user", "content": "Reset the simulator"},
            {"role": "assistant", "content": '{"operation":"unsupported"}'},
            {"role": "user", "content": "Take me to the kitchen"},
            {"role": "assistant", "content": '{"operation":"unsupported"}'},
            {"role": "user", "content": text},
        ],
    }
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    operation = json.loads(result["message"]["content"])
    if set(operation) != {"operation"} or operation["operation"] not in OPERATIONS:
        raise ValueError("Model returned an invalid operation")
    return operation["operation"]


class Robot:
    def __init__(self, scene=SCENE):
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.joints = self.model.actuator_trnid[:, 0]
        self.positions = self.model.jnt_qposadr[self.joints]
        self.velocities = self.model.jnt_dofadr[self.joints]
        self.target = self.data.qpos[self.positions].copy()
        names = tuple(self.model.joint(int(j)).name for j in self.joints)
        if names != ROBOT_ORDER:
            raise ValueError(f"Unexpected actuator joint order: {names}")
        self.policy = Go2Policy(Path(__file__).parent / "policies/go2_policy.onnx")
        self.target = DEFAULT_ISAAC[ISAAC_TO_ROBOT].copy()
        self.data.qpos[self.positions] = self.target
        self.data.qpos[2] = 0.42
        self.command = np.zeros(3)
        self.goal = None
        self.goal_position = None
        self.ignored_obstacle = None
        self.arrival_radius = 0.2
        self.hold_radius = 0.25
        self.outcome = "idle"
        self.route = []
        self.turn_heading = None
        self.turn_speed = -0.5
        self.deadline = 0.0
        self.next_policy = 0.0
        self.settled_since = None
        self.arrival_hold = False
        self.events = queue.Queue()
        self.data.ctrl[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.trunk = self.model.body("base").id
        self.mode = "standing"

    def step(self):
        if self.data.time >= self.next_policy:
            self.update_command()
            rotation = self.data.xmat[self.trunk].reshape(3, 3)
            if np.any(self.command):
                self.target = self.policy.step(
                    quat=self.data.qpos[3:7], lin_vel_world=self.data.qvel[:3],
                    ang_vel_world=rotation @ self.data.qvel[3:6],
                    joint_pos_robot=self.data.qpos[self.positions],
                    joint_vel_robot=self.data.qvel[self.velocities], command=self.command,
                )
            else:
                self.target += np.clip(DEFAULT_ISAAC[ISAAC_TO_ROBOT] - self.target, -0.05, 0.05)
                self.policy.prev_action[:] = 0
            if not np.all(np.isfinite(self.target)):
                raise RuntimeError("Walking policy returned invalid joint targets")
            self.next_policy += 0.02
        torque = self.policy.torques(self.target, self.data.qpos[self.positions], self.data.qvel[self.velocities])
        if not np.any(self.command):
            torque = 40 * (self.target - self.data.qpos[self.positions]) - 3 * self.data.qvel[self.velocities]
        self.data.ctrl[:] = np.clip(
            torque, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1]
        )
        mujoco.mj_step(self.model, self.data)

    def surroundings(self):
        position = self.data.xpos[self.trunk]
        rotation = self.data.xmat[self.trunk].reshape(3, 3)
        rays = {}
        hits = []
        for degrees in range(0, 360, 10):
            angle = np.deg2rad(degrees)
            direction = rotation @ np.array([np.cos(angle), np.sin(angle), 0.0])
            hit = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(self.model, self.data, position, direction,
                                    np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1, hit)
            low_hit = np.array([-1], dtype=np.int32)
            low_origin = np.array([position[0], position[1], 0.03])
            low_direction = np.array([direction[0], direction[1], 0.0])
            low_direction /= np.linalg.norm(low_direction)
            low_distance = mujoco.mj_ray(self.model, self.data, low_origin, low_direction,
                                        np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8), 1, -1, low_hit)
            if low_distance >= 0 and (distance < 0 or low_distance < distance):
                distance, hit = low_distance, low_hit
            reading = round(float(distance), 3) if 0 <= distance <= 5 else None
            cardinal = {0: "front", 90: "left", 180: "back", 270: "right"}.get(degrees)
            if cardinal:
                rays[cardinal] = reading
            if reading is not None:
                hits.append({"bearing_degrees": degrees, "distance_metres": reading, "geom_id": int(hit[0])})
        landmarks = {}
        for name in ("blue", "red"):
            target = self.data.site(name).xpos[:2]
            landmarks[name] = {"map_position_metres": target.tolist(),
                               "distance_metres": round(float(np.linalg.norm(target - position[:2])), 3)}
        return {"source": "simulated 360-degree range scan and known scene map", "range_metres": rays,
                "obstacle_returns": hits,
                "range_limit_metres": 5, "landmarks": landmarks}

    def finish(self, reason, succeeded=False):
        self.command[:] = 0
        self.goal = None
        self.goal_position = None
        self.ignored_obstacle = None
        self.route = []
        self.turn_heading = None
        self.mode = reason
        self.outcome = "succeeded" if succeeded else "failed"
        self.events.put(reason)

    def update_command(self):
        if self.data.xmat[self.trunk, 8] < 0.65:
            if self.mode != "fallen":
                self.finish("fallen")
            return
        heading = np.arctan2(self.data.xmat[self.trunk, 3], self.data.xmat[self.trunk, 0])
        if self.turn_heading is not None:
            error = (self.turn_heading - heading + np.pi) % (2 * np.pi) - np.pi
            yaw = np.clip(1.5 * error, -0.6, 0.6)
            self.command[:] = [self.turn_speed, 0, yaw]
            if abs(error) < 0.1:
                self.command[:] = 0
                if np.linalg.norm(self.data.qvel[:6]) < 0.15:
                    if self.settled_since is None:
                        self.settled_since = self.data.time
                    if self.data.time - self.settled_since > 0.5:
                        self.finish("Turn complete; holding posture", succeeded=True)
                else:
                    self.settled_since = None
            else:
                self.settled_since = None
        if self.goal is not None:
            position = self.data.xpos[self.trunk, :2]
            if len(self.route) > 1 and np.linalg.norm(self.route[0] - position) < 0.15:
                self.route.pop(0)
            delta = self.route[0] - position
            distance = float(np.linalg.norm(delta))
            error = (np.arctan2(delta[1], delta[0]) - heading + np.pi) % (2 * np.pi) - np.pi
            self.command[:] = [0.5 * np.cos(error), 0.5 * np.sin(error), 0]
            if len(self.route) == 1:
                self.arrival_hold = distance < self.arrival_radius or (self.arrival_hold and distance < self.hold_radius)
            if len(self.route) == 1 and self.arrival_hold:
                self.command[:] = 0
                if np.linalg.norm(self.data.qvel[:3]) < 0.1:
                    if self.settled_since is None:
                        self.settled_since = self.data.time
                    if self.data.time - self.settled_since >= 2:
                        self.finish(f"Arrived at {self.goal}; measured distance {distance:.3f} m", succeeded=True)
                else:
                    self.settled_since = None
            else:
                self.settled_since = None
        if (np.any(self.command) or self.goal is not None or self.turn_heading is not None) and self.data.time >= self.deadline:
            timed_walk = self.goal is None and self.turn_heading is None
            self.finish("Timed movement completed" if timed_walk else "Movement time limit reached; stopped", succeeded=timed_walk)
        if np.any(self.command):
            direction = float(np.rad2deg(np.arctan2(self.command[1], self.command[0])))
            hits = self.surroundings()["obstacle_returns"]
            blocked = False
            for hit in hits:
                angle = np.deg2rad(hit["bearing_degrees"] - direction)
                forward = hit["distance_metres"] * np.cos(angle)
                sideways = hit["distance_metres"] * np.sin(angle)
                if np.linalg.norm(self.command[:2]) > 0.01:
                    clearance = 0.25 if hit["geom_id"] == self.ignored_obstacle else 0.7
                    blocked = blocked or (0 < forward < clearance and abs(sideways) < 0.32)
                else:
                    blocked = blocked or hit["distance_metres"] < 0.4
            if blocked:
                self.finish("Path blocked by an obstacle; stopped")

    def snapshot(self):
        return {
            "simulation_seconds": round(float(self.data.time), 3),
            "position_metres": self.data.xpos[self.trunk].round(4).tolist(),
            "upright_cosine": round(float(self.data.xmat[self.trunk, 8]), 4),
            "base_speed_mps": round(float(np.linalg.norm(self.data.qvel[:3])), 4),
            "mode": self.mode,
            "walking_available": True,
            "goal": self.goal,
            "outcome": self.outcome,
            "heading_degrees": round(float(np.rad2deg(np.arctan2(self.data.xmat[self.trunk, 3], self.data.xmat[self.trunk, 0]))), 1),
            "route_metres": [point.tolist() for point in self.route],
        }

    def navigate_to(self, label, position, ignored_obstacle=None, radius=0.2, hold_radius=0.25):
        route = plan_route(self.model, self.data, self.data.xpos[self.trunk, :2], position, ignored_geom=ignored_obstacle)
        if not route:
            self.finish("No clear route to that destination")
            return False
        self.goal = label
        self.goal_position = np.asarray(position).copy()
        self.route = route
        self.ignored_obstacle = ignored_obstacle
        self.arrival_radius = radius
        self.hold_radius = hold_radius
        self.command[:] = 0
        self.deadline = self.data.time + 60
        self.settled_since = None
        self.arrival_hold = False
        self.mode = f"moving: {label}"
        self.outcome = "running"
        return True

    def execute(self, operation):
        if operation not in OPERATIONS:
            raise ValueError("Unsupported robot operation")
        if operation == "look":
            return json.dumps(self.surroundings())
        if operation in ("walk", "backward", "left", "right", "blue", "red"):
            if self.mode == "fallen":
                return "Robot has fallen. Restart the simulation to reset it."
            if np.any(self.command) or self.goal is not None or self.turn_heading is not None:
                return "A movement is active. Stop it before starting another."
            if operation in ("blue", "red"):
                self.navigate_to(operation, self.data.site(operation).xpos[:2])
                return json.dumps(self.snapshot())
            if operation in ("left", "right"):
                heading = np.arctan2(self.data.xmat[self.trunk, 3], self.data.xmat[self.trunk, 0])
                self.turn_heading = heading + (np.pi / 2 if operation == "left" else -np.pi / 2)
                # Choose the turning arc with more clearance in the known map.
                rotation = np.array([[np.cos(heading), -np.sin(heading)], [np.sin(heading), np.cos(heading)]])
                sign = 1 if operation == "left" else -1
                def clearance(speed):
                    score = float("inf")
                    for angle in np.linspace(0.1, np.pi / 2, 12):
                        point = self.data.xpos[self.trunk, :2] + rotation @ (speed / 0.6 * np.array([np.sin(angle), sign * (1 - np.cos(angle))]))
                        for geom in range(self.model.ngeom):
                            if self.model.geom_group[geom] == 5:
                                extent = np.abs(self.data.geom_xmat[geom].reshape(3, 3)) @ self.model.geom_size[geom]
                                score = min(score, float(np.linalg.norm(np.maximum(abs(point - self.data.geom_xpos[geom, :2]) - extent[:2], 0))))
                    return score
                self.turn_speed = max((-0.5, 0.5), key=clearance)
            self.command[:] = {"walk": [0.35, 0, 0], "backward": [-0.3, 0, 0],
                               "left": [0, 0, 0.6], "right": [0, 0, -0.6]}.get(operation, [0, 0, 0])
            self.deadline = self.data.time + (60 if self.goal else 30 if self.turn_heading is not None else 4)
            self.settled_since = None
            self.mode = f"moving: {operation}"
            self.outcome = "running"
            self.arrival_hold = False
            return json.dumps(self.snapshot())
        if operation == "unsupported":
            return "Commands: walk, walk backward, turn left/right, go to blue/red, look, stand, stop, status."
        if operation == "stand":
            if self.data.xmat[self.trunk, 8] < 0.7:
                return "Robot has fallen. Restart the simulation to reset it."
            self.mode = "standing"
            self.command[:] = 0
            self.goal = None
            self.goal_position = None
            self.ignored_obstacle = None
            self.outcome = "succeeded"
            self.route = []
            self.turn_heading = None
        if operation == "stop":
            self.mode = "stopped; holding standing posture"
            self.command[:] = 0
            self.goal = None
            self.goal_position = None
            self.ignored_obstacle = None
            self.outcome = "cancelled"
            self.route = []
            self.turn_heading = None
        return json.dumps(self.snapshot())


def read_input(commands):
    while True:
        try:
            text = input().strip()
        except EOFError:
            commands.put("/quit")
            return
        commands.put(text)
        if text.lower() == "/quit":
            return


def run(headless, jump_course=False):
    robot = Robot(Path(__file__).parent / "jump_scene.xml" if jump_course else SCENE)
    mission = MissionRunner(robot)
    commands = queue.Queue()
    threading.Thread(target=read_input, args=(commands,), daemon=True).start()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    pending = None
    generation = 0
    pending_generation = 0
    viewer = None
    if not headless:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(robot.model, robot.data)
        viewer.cam.lookat[:] = [1, 0.5, 0.25]
        viewer.cam.distance = 5
        viewer.cam.elevation = -30
        viewer.opt.geomgroup[5] = 1
    print("Go2 ready. Example mission: go to blue then turn left then go to red. Obstacles are evaluated automatically. 'jump' clears an eligible hurdle ahead or jumps in place in clear space. /stop cancels the queue. /quit exits.", flush=True)
    next_frame = time.monotonic()
    next_report = time.monotonic() + 5
    try:
        while viewer is None or viewer.is_running():
            while not commands.empty():
                text = commands.get_nowait()
                if text.lower().strip().strip(" .!?\\/") in ("quit", "exit"):
                    return
                direct = direct_operation(text)
                if direct == "stop":
                    generation += 1
                    mission.cancel()
                    print(json.dumps(mission.snapshot()), flush=True)
                elif direct is not None:
                    if direct == "stand":
                        generation += 1
                        mission.cancel()
                    if direct in ("look", "status"):
                        print(robot.execute(direct) if direct == "look" else json.dumps(mission.snapshot()), flush=True)
                    else:
                        print(mission.submit({"steps": [direct], "obstacle_policy": "model"}), flush=True)
                elif text:
                    if pending is not None:
                        print("Qwen is processing a request. /stop and /status remain available.", flush=True)
                    else:
                        pending_generation = generation
                        state = {"robot": robot.snapshot(), "environment": robot.surroundings()}
                        pending = executor.submit(interpret_plan, text, state)
                        print("Qwen is interpreting…", flush=True)
            if pending is not None and pending.done():
                try:
                    operation = pending.result()
                    if pending_generation == generation:
                        print(mission.submit(operation), flush=True)
                    else:
                        print("Discarded the reply because Stop was requested.", flush=True)
                except Exception as error:
                    print(f"Qwen request failed: {error}", flush=True)
                pending = None
            mission.step()
            while not robot.events.empty():
                print(robot.events.get_nowait(), flush=True)
            now = time.monotonic()
            if now >= next_report:
                if robot.goal is not None:
                    distance = np.linalg.norm(robot.goal_position - robot.data.xpos[robot.trunk, :2])
                    speed = np.linalg.norm(robot.data.qvel[:3])
                    print(f"Moving toward {robot.goal}. Distance {distance:.2f} m, measured speed {speed:.2f} m/s.", flush=True)
                next_report = now + 5
            if viewer is not None and now >= next_frame:
                viewer.sync()
                next_frame = now + 1 / 30
            time.sleep(float(robot.model.opt.timestep))
    finally:
        if viewer is not None:
            viewer.close()
        executor.shutdown(wait=False, cancel_futures=True)
        mission.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--jump-course", action="store_true", help="Include the validated 5 cm jump hurdle")
    args = parser.parse_args()
    try:
        run(args.headless, args.jump_course)
    except KeyboardInterrupt:
        pass
