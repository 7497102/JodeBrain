import time
import threading
import unittest
import numpy as np
from robot_chat import Robot
from missions import MissionRunner, validate_plan, obstacle_ahead
from test_robot import advance


def complete(mission, seconds=180):
    for _ in range(round(seconds / mission.robot.model.opt.timestep)):
        mission.step()
        if mission.pending:
            time.sleep(0.001)
        if mission.status != "running" and mission.jump is None:
            return
    raise AssertionError(mission.snapshot())


class MissionTests(unittest.TestCase):
    def test_jump_then_blue_left_red(self):
        robot = Robot('jump_scene.xml')
        advance(robot, 2)
        observed = []
        def decide(obstacle):
            observed.append(obstacle)
            return 'jump'
        mission = MissionRunner(robot, decide)
        try:
            mission.submit({'steps': ['blue', 'left', 'red'], 'obstacle_policy': 'model'})
            complete(mission)
            print(mission.snapshot(), flush=True)
            self.assertTrue(observed[0]['jump_ready'])
            self.assertEqual(mission.status, 'completed')
            self.assertEqual(mission.completed, ['blue', 'left', 'red'])
            self.assertTrue(mission.last_jump['succeeded'])
            self.assertGreater(mission.last_jump['airborne_seconds'], 0.08)
            self.assertLess(robot.surroundings()['landmarks']['red']['distance_metres'], 0.25)
        finally:
            mission.close()

    def test_jump_in_place(self):
        mission = MissionRunner(Robot())
        try:
            mission.submit({'steps': ['jump'], 'obstacle_policy': 'model'})
            complete(mission)
            self.assertEqual(mission.status, 'completed', mission.snapshot())
            self.assertTrue(mission.last_jump['succeeded'])
        finally:
            mission.close()

    def test_cancel_during_flight(self):
        mission = MissionRunner(Robot())
        try:
            mission.submit({'steps': ['jump', 'blue'], 'obstacle_policy': 'model'})
            while mission.jump is None or not mission.jump.flight_started:
                mission.step()
            mission.cancel()
            complete(mission)
            self.assertEqual(mission.status, 'cancelled')
            self.assertFalse(mission.steps)
            self.assertGreater(mission.robot.data.xmat[mission.robot.trunk, 8], 0.95)
        finally:
            mission.close()

    def test_invalid_plan_is_atomic(self):
        mission = MissionRunner(Robot())
        try:
            with self.assertRaises(ValueError):
                mission.submit({'steps': ['blue', 'green'], 'obstacle_policy': 'model'})
            self.assertEqual(mission.status, 'idle')
            self.assertFalse(mission.steps)
        finally:
            mission.close()

    def test_stop_discards_obstacle_decision(self):
        release = threading.Event()
        robot = Robot('jump_scene.xml')
        advance(robot, 2)
        def decide(obstacle):
            release.wait(5)
            return 'jump'
        mission = MissionRunner(robot, decide)
        try:
            mission.submit({'steps': ['blue', 'red'], 'obstacle_policy': 'model'})
            mission.step()
            future = mission.pending
            self.assertIsNotNone(future)
            mission.cancel()
            release.set()
            if not future.cancelled():
                future.result(timeout=5)
            for _ in range(100):
                mission.step()
            self.assertIsNone(mission.jump)
            self.assertEqual(mission.status, 'cancelled')
            self.assertFalse(mission.completed)
        finally:
            release.set()
            mission.close()

    def test_failure_clears_remaining_steps(self):
        mission = MissionRunner(Robot('jump_scene.xml'))
        mission.robot.model.geom_size[mission.robot.model.geom('hurdle').id, 2] = 0.15
        try:
            mission.submit({'steps': ['jump', 'red'], 'obstacle_policy': 'model'})
            complete(mission)
            self.assertEqual(mission.status, 'failed')
            self.assertFalse(mission.steps)
            self.assertFalse(mission.completed)
        finally:
            mission.close()

    def test_explicit_jump_then_markers_after_idle(self):
        for steps in (['jump', 'blue', 'left', 'red'], ['jump', 'blue', 'red']):
            robot = Robot('jump_scene.xml')
            advance(robot, 13.428)
            mission = MissionRunner(robot)
            try:
                mission.submit({'steps': steps, 'obstacle_policy': 'model'})
                complete(mission)
                self.assertEqual(mission.status, 'completed', mission.snapshot())
                self.assertEqual(mission.completed, steps)
                self.assertTrue(mission.last_jump['succeeded'])
            finally:
                mission.close()

    def test_tall_obstacle_overrides_jump(self):
        robot = Robot()
        advance(robot, 2)
        self.assertFalse(obstacle_ahead(robot, robot.data.site('red').xpos[:2])['jump_ready'])
        mission = MissionRunner(robot, lambda obstacle: 'jump')
        try:
            mission.submit({'steps': ['red'], 'obstacle_policy': 'model'})
            complete(mission)
            self.assertEqual(mission.status, 'completed', mission.snapshot())
            self.assertIsNone(mission.last_jump)
        finally:
            mission.close()


if __name__ == '__main__':
    unittest.main()
