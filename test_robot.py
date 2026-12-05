"""Headless acceptance checks for the pretrained policy and virtual commands."""
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest

import mujoco
import numpy as np

from robot_chat import Robot, direct_operation


def advance(robot, seconds):
    for _ in range(round(seconds / robot.model.opt.timestep)):
        robot.step()
        if robot.data.xmat[robot.trunk, 8] < 0.65:
            raise AssertionError("Robot fell")
        for contact in robot.data.contact:
            if 5 in robot.model.geom_group[[contact.geom1, contact.geom2]]:
                raise AssertionError("Robot contacted an obstacle")


class RobotTests(unittest.TestCase):
    def test_marker_from_three_headings(self):
        for heading in (0, np.pi / 2, np.pi):
            with self.subTest(heading=heading):
                robot = Robot()
                robot.data.qpos[3:7] = [np.cos(heading / 2), 0, 0, np.sin(heading / 2)]
                mujoco.mj_forward(robot.model, robot.data)
                advance(robot, 2)
                robot.execute("blue")
                advance(robot, 62)
                print(json.dumps(robot.snapshot()), flush=True)
                self.assertIn("Arrived at blue", robot.mode)
                self.assertLess(robot.surroundings()["landmarks"]["blue"]["distance_metres"], 0.25)

    def test_walk_and_stop(self):
        robot = Robot()
        advance(robot, 2)
        start = robot.data.qpos[:2].copy()
        robot.execute("walk")
        advance(robot, 3)
        self.assertGreater(np.linalg.norm(robot.data.qpos[:2] - start), 0.5)
        robot.execute("stop")
        advance(robot, 2)
        self.assertLess(np.linalg.norm(robot.data.qvel[:3]), 0.1)

    def test_obstacle(self):
        robot = Robot()
        robot.data.qpos[1] = 1
        mujoco.mj_forward(robot.model, robot.data)
        self.assertAlmostEqual(robot.surroundings()["range_metres"]["front"], 0.75, places=2)
        advance(robot, 2)
        robot.execute("walk")
        advance(robot, 4)
        self.assertIn("blocked", robot.mode)

    def test_backward_and_turns(self):
        for operation in ("backward", "left", "right"):
            with self.subTest(operation=operation):
                robot = Robot()
                advance(robot, 2)
                start = robot.data.qpos[0]
                robot.execute(operation)
                advance(robot, 32 if operation in ("left", "right") else 4)
                if operation == "backward":
                    self.assertLess(robot.data.qpos[0], start - 0.25)
                else:
                    heading = np.arctan2(robot.data.xmat[robot.trunk, 3], robot.data.xmat[robot.trunk, 0])
                    self.assertIn("Turn complete", robot.mode)
                    self.assertAlmostEqual(heading, np.pi / 2 if operation == "left" else -np.pi / 2, delta=0.15)

    def test_red_marker_routes_around_box(self):
        robot = Robot()
        advance(robot, 2)
        robot.execute("red")
        self.assertGreater(len(robot.route), 1)
        advance(robot, 62)
        self.assertIn("Arrived at red", robot.mode)
        self.assertIsNone(robot.goal)

    def test_left_then_red(self):
        robot = Robot()
        advance(robot, 2)
        robot.execute("left")
        advance(robot, 32)
        self.assertIn("Turn complete", robot.mode)
        robot.execute("red")
        advance(robot, 62)
        self.assertIn("Arrived at red", robot.mode)
        self.assertLess(robot.surroundings()["landmarks"]["red"]["distance_metres"], 0.25)

    def test_interrupted_red_then_blue_then_red(self):
        robot = Robot()
        advance(robot, 10.388)
        robot.execute("red")
        advance(robot, 19.274)
        robot.execute("stop")
        advance(robot, 2.284)
        robot.execute("blue")
        advance(robot, 21.722)
        self.assertIn("Arrived at blue", robot.mode)
        robot.execute("red")
        advance(robot, 62)
        self.assertIn("Arrived at red", robot.mode)

    def test_repeated_marker_changes(self):
        robot = Robot()
        advance(robot, 10)
        for marker in ("blue", "red", "blue", "red"):
            robot.execute(marker)
            advance(robot, 62)
            self.assertIn(f"Arrived at {marker}", robot.mode, robot.snapshot())

    def test_explicit_commands(self):
        self.assertEqual(direct_operation("walk\\"), "walk")
        self.assertEqual(direct_operation("walk backward"), "backward")
        self.assertEqual(direct_operation("/stop"), "stop")

    def test_stop_discards_pending_interpretation(self):
        code = (
            "import time, robot_chat; "
            "robot_chat.interpret_plan = lambda *args: (time.sleep(0.5), {'steps':['blue'],'obstacle_policy':'model'})[1]; "
            "robot_chat.run(True)"
        )
        process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", "-c", code], cwd=Path(__file__).parent,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        try:
            process.stdin.write("Please navigate to the marker\n/stop\n")
            process.stdin.flush()
            time.sleep(3)
            output, errors = process.communicate("/status\n/quit\n", timeout=10)
            self.assertEqual(process.returncode, 0, errors)
            self.assertIn("Discarded the reply because Stop was requested.", output)
            self.assertNotIn('"mode": "moving:', output)
            self.assertIn('"mode": "stopped; holding standing posture"', output)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()


if __name__ == "__main__":
    unittest.main()
