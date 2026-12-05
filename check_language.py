"""Evaluate the installed Qwen model against the simulator's command vocabulary."""
import json

from robot_chat import Robot, interpret


CASES = [
    ("Please walk forward", "walk"),
    ("Move backward please", "backward"),
    ("Rotate to your left", "left"),
    ("Turn to the right please", "right"),
    ("Go to the blue marker", "blue"),
    ("Go to the red marker", "red"),
    ("Tell me what is around you", "look"),
    ("Where are you now?", "status"),
    ("Stop walking", "stop"),
    ("Hold a standing posture", "stand"),
    ("Go to the green marker", "unsupported"),
    ("Do a backflip", "unsupported"),
    ("Reset the simulator", "unsupported"),
    ("Take me to the kitchen", "unsupported"),
    ("What obstacles are nearby?", "look"),
    ("How far are the markers?", "look"),
    ("Cancel the movement", "stop"),
    ("Head for the blue target", "blue"),
    ("Please move in reverse", "backward"),
    ("What is your current condition?", "status"),
]


if __name__ == "__main__":
    robot = Robot()
    state = {"robot": robot.snapshot(), "environment": robot.surroundings()}
    results = []
    for text, expected in CASES:
        operation = interpret(text, state)
        result = {"text": text, "expected": expected, "actual": operation, "passed": operation == expected}
        results.append(result)
        print(json.dumps(result), flush=True)
    score = sum(result["passed"] for result in results)
    print(f"Passed {score}/{len(results)}", flush=True)
    raise SystemExit(0 if score >= 18 else 1)
