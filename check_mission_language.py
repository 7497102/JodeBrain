"""Live Ollama interpretation, obstacle choice, and physics acceptance scenario."""
from missions import MissionRunner, interpret_plan
from robot_chat import Robot
from test_missions import complete
from test_robot import advance

plan = interpret_plan("go to blue, jump over obstacle if detected, after going to blue turn left and go to red")
assert plan == {'steps': ['blue', 'left', 'red'], 'obstacle_policy': 'model'}, plan
robot = Robot('jump_scene.xml')
advance(robot, 2)
mission = MissionRunner(robot)
try:
    mission.submit(plan)
    complete(mission)
    print(mission.snapshot())
    assert mission.status == 'completed'
    assert mission.last_jump and mission.last_jump['succeeded']
finally:
    mission.close()
