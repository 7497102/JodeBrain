# Jodebrain virtual Go2

The first demo takes one spoken request, “Go to the blue marker and tell me when you arrive.” The Go2 acknowledges it, walks across a flat MuJoCo scene, stops, and reports its measured distance from the marker. While it walks, the operator can ask for progress or cancel the task.

## Starting point

The local Menagerie scene is `mujoco_menagerie-main/unitree_go2/scene.xml`. Its included Go2 model has 12 torque motors and a home keyframe. Start by loading it with the MuJoCo Python runtime. Add Jodebrain landmarks in a project-owned scene. Keep the upstream model available as a reference.

## Local model and voice

Start with Ollama's `qwen3:4b`, a 2.5 GB Q4_K_M download. The laptop has a 4 GiB RTX 3050. Start with a 2,048-token context and short replies. Benchmark with the simulator rendering because weights, context, runtime buffers, and graphics share memory. If performance is poor, compare `qwen3:1.7b` on the same commands. Choose using command accuracy and response time together. [Model details](https://ollama.com/library/qwen3:4b) · [Available sizes](https://ollama.com/library/qwen3/tags)

Use text first. For voice, add push-to-talk with whisper.cpp and the multilingual base model on CPU, then speak replies using an installed Windows offline voice. Keep a visible transcript and a stop button. Test speech with the operator's actual language and microphone. [whisper.cpp](https://github.com/ggml-org/whisper.cpp)

## Execution and reporting

Run physics and locomotion at their own fixed cadence. The language service receives a compact state snapshot and proposes one supported operation, such as going to a known waypoint, asking for status, or clarifying a destination. Validate the operation and arguments before starting it. Give each task an ID. Handle stop immediately in the executor so a pending model reply cannot resume a cancelled task. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)

Record task transitions, simulation time, robot pose, distance to goal, and failure reason. Emit progress on request and completion or failure automatically. Answer robot questions from measured state, task-history questions from the event log, and project questions from selected local documents. For missing information, say which reading or source is unavailable.

## Implementation order

| Milestone | Deliverable | Proposed acceptance test |
| --- | --- | --- |
| 1. Stand and report | Load the scene, reset to home, add a joint controller, expose pose and simulation time | Hold an upright stance for 30 simulated seconds and repeat after reset. A typed status query matches the recorded pose. |
| 2. Walk to a marker | Integrate a compatible Go2 walking controller. Verify joint ordering, gains, timestep, velocity commands, and torque limits. Add one waypoint on a clear floor. | From three starting headings, stop within 0.25 m of a marker 2 m away and stay upright and stationary for two seconds. |
| 3. Follow typed instructions | Connect Qwen to the executor and task log. Support go-to, stop, status, clarification, and last-task report. | Replay 20 requests including paraphrases, ambiguous names, interruptions, and unreachable targets. Require at least 18 correct outcomes and zero false completion reports. |
| 4. Speak and listen | Add push-to-talk, transcription, and spoken reports | Complete the first demo by voice. During a second run, cancel mid-walk and confirm both the physical stop and the cancellation report. |
| 5. Extend the world | Add a second room, obstacles, route planning, and local project-document lookup | Report a blocked route, distinguish known map locations from sensor observations, and cite the document used for a factual answer. |

Save initial conditions, controller version, model tag/digest, task events, and timing for each evaluation. Track command accuracy, time to first reply, simulation speed, falls, and final position error. Consider locomotion training after the baseline identifies a specific movement it cannot perform.
