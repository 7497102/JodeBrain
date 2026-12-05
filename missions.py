"""Validated Qwen plans and sequential, measured simulation missions."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import urllib.request

import mujoco
import numpy as np
from jumping import JumpController, MAX_HEIGHT, MAX_DEPTH

ACTIONS = ("blue", "red", "left", "right", "walk", "backward", "jump", "stand", "look", "status")


def ask_model(prompt, payload, schema):
    body = {"model": "qwen3:4b", "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 300},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": json.dumps(payload)}]}
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(json.load(response)["message"]["content"])


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"steps", "obstacle_policy"}:
        raise ValueError("Invalid mission format")
    steps = plan["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12 or any(s not in ACTIONS for s in steps):
        raise ValueError("Mission needs 1–12 supported actions with blue/red destinations")
    if plan["obstacle_policy"] not in ("model", "around"):
        raise ValueError("Invalid obstacle policy")
    return plan


def interpret_plan(text, state=None):
    schema = {"type": "object", "properties": {
        "steps": {"type": "array", "items": {"type": "string", "enum": list(ACTIONS) + ["unsupported"]}},
        "obstacle_policy": {"type": "string", "enum": ["model", "around"]}},
        "required": ["steps", "obstacle_policy"], "additionalProperties": False}
    result = ask_model(
        "Translate the request into an ordered robot mission. Only blue and red destinations exist. "
        "Return unsupported for ANY unsupported action or destination. Preserve order and repeats. "
        "A jump conditional on an obstacle is obstacle_policy=model, never an explicit jump step. "
        "Use model by default, around if user forbids jumping. Include explicit jump in the queue "
        "and preserve ALL following actions. Semicolons and 'then' separate actions. "
        "Example: jump; go to blue then turn left then go to red "
        "=> {\"steps\":[\"jump\",\"blue\",\"left\",\"red\"],\"obstacle_policy\":\"model\"}. "
        "Example: jump; go to blue then go to red "
        "=> {\"steps\":[\"jump\",\"blue\",\"red\"],\"obstacle_policy\":\"model\"}. "
        "Example: go to blue, jump over obstacles if detected, after reaching blue turn left and go to red "
        "=> {\"steps\":[\"blue\",\"left\",\"red\"],\"obstacle_policy\":\"model\"}. "
        "Do not repeat a destination merely mentioned as an after-condition.",
        {"request": text, "state": state}, schema)
    return validate_plan(result)


def choose_obstacle_action(measurement):
    result = ask_model("Choose how to pass this measured obstacle. Choose jump when jump_ready is true, "
                       "otherwise around. Only the executor controls motors. Return JSON.", measurement,
                       {"type": "object", "properties": {"action": {"type": "string", "enum": ["jump", "around"]}},
                        "required": ["action"], "additionalProperties": False})
    if result not in ({"action": "jump"}, {"action": "around"}):
        raise ValueError("Invalid obstacle decision")
    return result["action"]


def obstacle_ahead(robot, target):
    position = robot.data.xpos[robot.trunk, :2]
    delta = np.asarray(target) - position
    distance = np.linalg.norm(delta)
    if distance < 0.25:
        return None
    direction = delta / distance
    sideways = np.array([-direction[1], direction[0]])
    heading = robot.data.xmat[robot.trunk].reshape(3, 3)[:2, 0]
    candidates = []
    for geom in range(robot.model.ngeom):
        if robot.model.geom_group[geom] != 5 or robot.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        centre = robot.data.geom_xpos[geom]
        extent = np.abs(robot.data.geom_xmat[geom].reshape(3, 3)) @ robot.model.geom_size[geom]
        offset = centre[:2] - position
        along = float(offset @ direction)
        if not 0 < along < distance or abs(offset @ sideways) > abs(sideways) @ extent[:2] + 0.25:
            continue
        height = float(centre[2] + extent[2])
        depth = float(2 * (abs(direction) @ extent[:2]))
        ready = (height <= MAX_HEIGHT + 1e-6 and depth <= MAX_DEPTH + 1e-6
                 and 0.27 <= along <= 0.34 and abs(offset @ sideways) < 0.05
                 and heading @ direction > 0.995 and robot.data.xmat[robot.trunk, 8] > 0.98
                 and np.linalg.norm(robot.data.qvel[:6]) < 0.15)
        landing = position + direction * 0.65
        for other in range(robot.model.ngeom):
            if other == geom or robot.model.geom_group[other] != 5:
                continue
            other_extent = np.abs(robot.data.geom_xmat[other].reshape(3, 3)) @ robot.model.geom_size[other]
            if np.all(abs(landing - robot.data.geom_xpos[other, :2]) < other_extent[:2] + 0.4):
                ready = False
        candidates.append({"geom_id": geom, "distance_metres": along, "height_metres": height,
                           "depth_metres": depth, "jump_ready": bool(ready)})
    return min(candidates, key=lambda item: item["distance_metres"], default=None)


class MissionRunner:
    def __init__(self, robot, decide=choose_obstacle_action):
        self.robot = robot
        self.decide = decide
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.steps = deque()
        self.completed = []
        self.active = None
        self.status = "idle"
        self.jump = None
        self.last_jump = None
        self.policy = "model"
        self.resume_at = None
        self.cleared_obstacle = None

    def snapshot(self):
        return {**self.robot.snapshot(), "mission": {"status": self.status, "active": self.active,
                "remaining": list(self.steps), "completed": self.completed.copy(), "last_jump": self.last_jump}}

    def submit(self, plan):
        validate_plan(plan)
        if self.status == "running" or self.jump is not None:
            return "A mission is active. Use /stop before replacing it."
        self.steps = deque(plan["steps"])
        self.policy = plan["obstacle_policy"]
        self.completed = []
        self.last_jump = None
        self.status = "running"
        return json.dumps(self.snapshot())

    def cancel(self):
        self.steps.clear()
        self.active = None
        self.status = "cancelled"
        self.resume_at = None
        if self.pending:
            self.pending.cancel()
            self.pending = None
        if self.jump:
            self.jump.cancel()
        self.robot.execute("stop")

    def fail(self, reason):
        self.robot.finish(reason)
        self.status = "failed"
        self.steps.clear()
        self.active = None

    def step(self):
        r = self.robot
        if self.jump:
            self.jump.step()
            if self.jump.done:
                jump = self.jump
                self.last_jump = jump.report()
                self.jump = None
                r.events.put(json.dumps(self.last_jump))
                if self.status == "cancelled":
                    return
                if not jump.succeeded:
                    self.fail(jump.reason)
                else:
                    self.resume_at = r.data.time + 2
                    self.cleared_obstacle = jump.obstacle_id
                    r.mode = "settling into walking posture after jump"
            return
        r.step()
        if self.status != "running":
            return
        if r.mode == "fallen":
            self.fail("Mission stopped because the robot fell")
            return
        if self.resume_at is not None:
            if r.data.time < self.resume_at:
                return
            self.resume_at = None
            if self.active in ("blue", "red"):
                r.navigate_to(self.active, r.data.site(self.active).xpos[:2], ignored_obstacle=self.cleared_obstacle)
            else:
                r.finish("Jump complete", succeeded=True)
            return
        if self.pending:
            if not self.pending.done():
                return
            try:
                decision = self.pending.result()
            except Exception as error:
                self.pending = None
                self.fail(f"Obstacle decision failed: {error}")
                return
            self.pending = None
            obstacle = obstacle_ahead(r, r.data.site(self.active).xpos[:2])
            if decision == "jump" and obstacle and obstacle["jump_ready"]:
                self.jump = JumpController(r, forward=True, obstacle_id=obstacle["geom_id"])
                r.mode = "jumping over obstacle"
                r.events.put("Qwen chose jump. Measured launch conditions accepted.")
            else:
                r.events.put("Following the route around obstacles.")
                r.navigate_to(self.active, r.data.site(self.active).xpos[:2])
            return
        if self.active:
            if r.outcome == "running":
                return
            if r.outcome != "succeeded":
                self.fail("Mission stopped: " + r.mode)
                return
            self.completed.append(self.active)
            r.events.put(f"Mission step complete: {self.active}")
            self.active = None
        if not self.steps:
            self.status = "completed"
            r.events.put("Mission completed.")
            return
        # Wait for initial settling before starting a new physical action.
        if r.data.time < 2 or np.linalg.norm(r.data.qvel[:6]) > 0.15:
            return
        self.active = self.steps.popleft()
        if self.active == "jump":
            forward = r.data.xmat[r.trunk].reshape(3, 3)[:2, 0]
            obstacle = obstacle_ahead(r, r.data.xpos[r.trunk, :2] + forward)
            if obstacle and obstacle["jump_ready"]:
                self.jump = JumpController(r, forward=True, obstacle_id=obstacle["geom_id"])
                r.mode = "jumping over obstacle"
                r.events.put("Jump command: clearing the eligible hurdle ahead.")
                return
            if r.data.xmat[r.trunk, 8] < 0.98 or any(h["distance_metres"] < 0.5 for h in r.surroundings()["obstacle_returns"]):
                self.fail("Cannot jump here: nearby obstacle is outside the supported launch conditions. Try go to blue for route planning.")
                return
            self.jump = JumpController(r)
            r.mode = "jumping in place"
        elif self.active in ("blue", "red"):
            obstacle = obstacle_ahead(r, r.data.site(self.active).xpos[:2])
            if obstacle and self.policy == "model":
                self.pending = self.executor.submit(self.decide, obstacle)
                r.mode = "waiting for Qwen obstacle decision"
            else:
                target = r.data.site(self.active).xpos[:2]
                ignored = None
                if self.cleared_obstacle is not None:
                    offset = r.data.geom_xpos[self.cleared_obstacle, :2] - r.data.xpos[r.trunk, :2]
                    if np.linalg.norm(offset) < 0.7 and offset @ (target - r.data.xpos[r.trunk, :2]) < 0:
                        ignored = self.cleared_obstacle
                r.navigate_to(self.active, target, ignored_obstacle=ignored)
                self.cleared_obstacle = None
        else:
            result = r.execute(self.active)
            if self.active in ("look", "status", "stand"):
                r.events.put(result)
                r.outcome = "succeeded"

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
