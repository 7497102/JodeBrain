"""Torque-driven Go2 jumps with measured flight and landing outcomes."""
import mujoco
import numpy as np


MAX_HEIGHT = 0.05
MAX_DEPTH = 0.05


class JumpController:
    def __init__(self, robot, forward=False, obstacle_id=None):
        self.robot = robot
        self.forward = forward
        self.obstacle_id = obstacle_id
        self.started = robot.data.time
        self.start_position = robot.data.xpos[robot.trunk].copy()
        rotation = robot.data.xmat[robot.trunk].reshape(3, 3)
        self.direction = rotation[:, 0].copy()
        self.direction[2] = 0
        self.direction /= np.linalg.norm(self.direction)
        self.feet = [robot.model.geom(name).id for name in ("FL", "FR", "RL", "RR")]
        self.mass = float(robot.model.body_mass.sum())
        self.jacobian = np.zeros((3, robot.model.nv))
        self.airborne_seconds = 0.0
        self.flight_started = False
        self.landing_since = None
        self.max_height = float(self.start_position[2])
        self.done = False
        self.succeeded = False
        self.reason = "preparing jump"
        self.cancelled = False
        robot.command[:] = 0

    def cancel(self):
        self.cancelled = True

    def step(self):
        robot = self.robot
        model, data = robot.model, robot.data
        elapsed = data.time - self.started
        crouching = elapsed < 0.6 and not self.cancelled
        pose = np.tile([0, 1.1, -2.2] if crouching else [0, 0.9, -1.8], 4)
        torque = 100 * (pose - data.qpos[robot.positions]) - 3 * data.qvel[robot.velocities]
        if 0.6 <= elapsed < 0.9 and not self.cancelled:
            allocation = np.zeros((6, 12))
            for index, geom in enumerate(self.feet):
                offset = data.geom_xpos[geom] - data.subtree_com[robot.trunk]
                allocation[:3, index * 3:index * 3 + 3] = np.eye(3)
                allocation[3:, index * 3:index * 3 + 3] = [
                    [0, -offset[2], offset[1]],
                    [offset[2], 0, -offset[0]],
                    [-offset[1], offset[0], 0],
                ]
            rotation = data.xmat[robot.trunk].reshape(3, 3)
            moment = 100 * np.cross(rotation[:, 2], [0, 0, 1]) - 10 * (rotation @ data.qvel[3:6])
            force = self.mass * (30 * self.direction if self.forward else np.zeros(3))
            force[2] = self.mass * (9.81 + (80 if self.forward else 35))
            foot_forces = np.linalg.lstsq(allocation, np.r_[force, moment], rcond=None)[0].reshape(4, 3)
            torque = np.zeros(12)
            for geom, foot_force in zip(self.feet, foot_forces):
                mujoco.mj_jacGeom(model, data, self.jacobian, None, geom)
                torque -= self.jacobian[:, robot.velocities].T @ foot_force
        data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)
        self.max_height = max(self.max_height, float(data.xpos[robot.trunk, 2]))
        grounded = any(contact.geom1 in self.feet or contact.geom2 in self.feet for contact in data.contact)
        if elapsed > 0.6 and data.ncon == 0:
            self.airborne_seconds += model.opt.timestep
            self.flight_started = True
        obstacle_contact = any(5 in model.geom_group[[contact.geom1, contact.geom2]] for contact in data.contact)
        if obstacle_contact or data.xmat[robot.trunk, 8] < 0.65:
            self.done = True
            self.reason = "Jump failed due to obstacle contact or loss of upright posture"
        stable = grounded and data.xmat[robot.trunk, 8] > 0.95 and np.linalg.norm(data.qvel[:6]) < 0.15
        if not self.done and elapsed > 1.2 and stable:
            if self.landing_since is None:
                self.landing_since = data.time
            if data.time - self.landing_since >= 0.5:
                self.done = True
                cleared = True
                if self.obstacle_id is not None:
                    edge = data.geom_xpos[self.obstacle_id] @ self.direction
                    extent = np.abs(data.geom_xmat[self.obstacle_id].reshape(3, 3).T @ self.direction) @ model.geom_size[self.obstacle_id]
                    cleared = min(data.geom_xpos[geom] @ self.direction - 0.022 for geom in self.feet) > edge + extent
                self.succeeded = self.flight_started and self.airborne_seconds >= 0.08 and cleared and not self.cancelled
                self.reason = "Jump landed and settled" if self.succeeded else "Jump cancelled or clearance not achieved"
        else:
            self.landing_since = None
        if elapsed >= 5:
            self.done = True
            self.reason = "Jump landing timed out"
        if self.done:
            robot.target = pose.copy()
            robot.policy.prev_action[:] = 0
            robot.next_policy = data.time
            robot.command[:] = 0

    def report(self):
        return {"succeeded": self.succeeded, "reason": self.reason,
                "airborne_seconds": round(self.airborne_seconds, 3),
                "peak_base_height_metres": round(self.max_height, 3),
                "travel_metres": round(float(np.linalg.norm(self.robot.data.xpos[self.robot.trunk, :2] - self.start_position[:2])), 3)}
