# Virtual Go2 commands

Run from this project folder in PowerShell.

```powershell
.venv\Scripts\python.exe robot_chat.py
```

Qwen3 4B must be available in the local Ollama service. The walking policy runs on CPU through ONNX Runtime. The simulator owns physics and controls while Qwen interprets requests in a separate thread.

- `look` reports a simulated 360-degree horizontal range scan and distances to known map landmarks.
- `walk` moves forward for up to four simulated seconds.
- `walk backward` uses the same four-second time limit.
- `turn left` and `turn right` target a 90-degree heading change. The controller chooses a forward or backward arc using obstacle clearance, so the robot also changes position. Completion requires the heading and motion to settle, with a 30-second time limit.
- `go to blue` navigates toward the blue marker. The robot begins holding position within 0.2 m. Arrival requires remaining within 0.25 m, upright, and below 0.1 m/s for two seconds while it settles.
- `go to red` plans waypoints around the known box and follows them to the marker. Marker navigation has a 60-second time limit. Both marker commands retain the range-based obstacle stop.

- `/stop` cancels movement immediately and discards any earlier pending Qwen interpretation. Physical settling takes time.
- `stand`, `/status`, and `/quit` hold posture, report measurements, and exit.

Marker navigation uses forward and sideways walking commands, allowing the robot to change destinations without first pivoting. The console reports measured distance and speed every five seconds during navigation. The simulator displays the box obstacle.

Natural-language variants go through Qwen. Movement requests during an active movement are rejected until Stop or completion. The current world uses a known landmark and box-obstacle map and simulated range sensing. Route planning supports static boxes and includes room for turning arcs. Camera recognition, mapping unknown obstacles, voice, and durable task history remain future work. The walking policy is pretrained. This project has not retrained its weights.

## Jumps and multi-step missions

Run the small hurdle course with `.venv\Scripts\python.exe robot_chat.py --jump-course`.
Enter `go to blue, jump over obstacles if detected, after reaching blue turn left and go to red`.
Qwen produces an ordered queue. Conditional jumps are obstacle decisions during navigation.
Each action must finish successfully before the next begins. `/status` includes the queue,
completed steps, mission status, and measured jump outcome. `/stop` clears the queue and
discards pending decisions. During flight it cancels remaining thrust and lets the landing
controller settle. New missions are rejected until landing finishes.

`jump` clears an eligible hurdle directly ahead, or performs a jump in place with clear
surrounding space. For example, `jump; go to blue then turn left then go to red` clears
the starting hurdle and continues the queue after settling into walking posture.
Forward obstacle jumping is
currently validated for the course's 5 cm tall, 5 cm deep hurdle, from an aligned, stationary
launch position 27–34 cm before its centre. The executor rechecks these conditions after
Qwen chooses. Other obstacles use the route planner, including the original 60 cm tall box.
Automatic approach alignment and generalized obstacle jumping remain future work. If no
clear route exists, the mission stops with a failure rather than claiming arrival.

The jump uses bounded joint torques and real MuJoCo contacts. Success requires measured
flight, foot clearance past the hurdle, and an upright settled landing. It is a scripted
jump controller, with Qwen choosing the high-level action. No new RL policy was trained.
Plans support up to 12 steps using blue, red, left, right, walk, backward, jump, stand,
look, and status. Unknown destinations or actions reject the whole plan.

Run ` .venv\Scripts\python.exe -m unittest test_missions test_robot -v` for physics and
cancellation checks. Run `.venv\Scripts\python.exe check_mission_language.py` for the live
Qwen → hurdle jump → blue → left → red acceptance scenario. This uses the local Ollama service.

Run physics and language checks with the following commands.

```powershell
.venv\Scripts\python.exe -m unittest test_robot -v
.venv\Scripts\python.exe check_language.py
```

The language check covers 20 development examples, including prompt examples. Its score is a smoke test of the installed model. Physics tests check marker arrival from three headings, walking and stopping, reverse motion, turning, and blocked routes.

The ONNX policy and reference controller come from [Ferbin Richard's Go2 project](https://github.com/FERBIN12/go2-quadruped-locomotion-mujoco/tree/211d5bff1f5ca371b1876a30d2357873fce7a65b), under the included MIT license in `policies/LICENSE`. The source commit is recorded in `policies/source-commit.txt`. The policy SHA-256 is `7a9d4c7bdb2b0287bd0f66e4b79168bf56fa6bf5e8d6ebc26654f51c3142c0fa`.

The adapter verifies joint ordering, uses the policy's default pose and action scale, updates the policy at 50 Hz of simulated time, and clamps torques to the Go2 model limits. Zero movement commands use a standing PD hold to prevent drift observed with the policy's zero-velocity output.
