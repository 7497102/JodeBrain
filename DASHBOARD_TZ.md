# Jodebrain operator dashboard — technical specification (TZ)

**Objective.** Give one operator a local browser dashboard for the simulated Unitree Go2. The operator can observe the robot, control its movement, assign tasks, talk to it, interrupt it, and review measured results. A documented API gives a local script the same capabilities as the dashboard.

**First demonstration.** Open the dashboard, find the blue marker on the map, and say “Go to the blue marker and tell me when you arrive.” Watch the robot move, ask how far remains, and hear the measured result. Repeat the task and press Stop halfway through. The report must distinguish arrival from interruption.

**Initial scope.** One Windows laptop, one operator, one running MuJoCo scene and one active movement task. Use the Go2 scene, controller milestones, local model choice and waypoint arrival criteria in [the robot project plan](PROJECT_PLAN.md). All distances are metres, durations seconds, and API angles radians. Show degrees in the UI where labeled.

## Operator interface

| Area | Operator actions and required feedback |
| --- | --- |
| Live view | Show a top-down canvas map with robot position, heading, named landmarks, destination and scale. Show simulator online/offline, age of the last sample, and current motion state. Draw from live telemetry. The existing rotatable model can serve as a separate visual reference. |
| Manual control | Provide Stand, hold-to-move forward/back, turn left/right, and a persistent Stop button. Keyboard and pointer controls share handlers. Release stops manual motion. Ignore movement shortcuts while typing. Disable unavailable commands and explain why. |
| Tasks | Choose a known waypoint or type an instruction. Show the accepted goal, task ID, state, remaining distance and Cancel. On conflict, show the existing task and let the operator stop it or keep it running. |
| Conversation | Support typed messages, push-to-talk, visible transcription, spoken replies and mute. Render pending, understood, clarification and service-unavailable states. Keep text usable when microphone access is denied. Link action acknowledgments to their task. |
| Reports | Show current progress and a searchable task history with outcome, start/end time, goal, final distance, and failure or cancellation reason. Open a report from the task or the chat acknowledgment. |

Use semantic HTML, CSS Grid and plain JavaScript modules. On a wide screen place controls beside the map, with conversation and history below. On narrow screens stack panels and keep Stop reachable. Label controls for keyboard and screen-reader users, show numeric values beside graphics, and distinguish states with text as well as color.

## Runtime and data ownership

- Django serves the dashboard and static assets. Django REST Framework (DRF) exposes a versioned JSON API. The dashboard uses this API for every operation. Ship an OpenAPI schema and a runnable example client that submits a task, checks status, stops it and retrieves its report.
- A dedicated simulator worker owns MuJoCo and the controller. It consumes validated commands and publishes snapshots. A separate language/voice worker handles Ollama, local transcription and offline speech synthesis. Slow inference must leave the control loop and Stop responsive.
- Start with SQLite for durable tasks, messages, command receipts and events. Use short transactions and one active movement owner per robot. Keep only the latest high-rate snapshot in a bounded local channel. Persist task transitions and measurements needed for reports. Reassess storage if sustained writes delay control.
- For the first release, JavaScript polls telemetry at a proposed 5 Hz and fetches new events by cursor. Stop and manual inputs use immediate requests. On reconnect, reload the snapshot and active task, then resume events by ID. A simulator run ID distinguishes restarts.
- Use Django session authentication and CSRF protection for browser writes. Provide revocable DRF token authentication for local API clients. Bind to loopback for the single-laptop release. Keep model services behind the backend.

## REST API contract

Paths below are relative to `/api/v1/`. UUIDs identify tasks and messages. Async submissions return an ID and a status URL. Use UTC timestamps for the history and simulation time for movement measurements.

| Method and path | Contract |
| --- | --- |
| GET `robot/state/` | Return run ID, sample time, simulation time, connection and motion state, pose, active task ID and available controls. Represent unavailable measurements as null. |
| GET `scene/` | Return scene ID, map bounds, coordinate frame and named waypoint IDs and positions. |
| POST `robot/control/` | Accept stand, temporary manual velocity or stop. Return a command receipt. Velocity has bounded forward and turn rates and an expiry enforced by the worker. Stop has priority across input modes. |
| GET / POST `tasks/` | Filter and paginate history, or create a typed task such as go-to-waypoint. Return 202 on acceptance. |
| GET `tasks/{id}/` | Return goal, current state, elapsed simulation time, distance remaining and latest event. |
| POST `tasks/{id}/cancel/` | Request cancellation. Repeated requests return the same current outcome. |
| GET `tasks/{id}/report/` | Return measured outcome, final pose, goal error, timing and reason. An in-progress report is labeled provisional. |
| POST `chat/messages/` · GET `chat/messages/{id}/` | Submit text or a transcript and poll for a reply, clarification, or linked task. State questions read telemetry and history. |
| POST `voice/transcriptions/` · GET `voice/transcriptions/{id}/` | Accept a bounded audio upload and return a transcript or a specific recognition error. Submit the transcript through the same chat path as typed text. |
| GET `chat/messages/{id}/audio/` | Retrieve locally synthesized reply audio for playback when enabled. |
| GET `events/?after={id}` | Return ordered events after a cursor, including task transitions and chat replies. |
| GET `schema/` | Return the published OpenAPI contract with authentication, examples, units, limits and error definitions. |

Example task body: `{"kind":"go_to_waypoint","waypoint_id":"blue"}`. Motion and chat submissions carry a client-generated request ID. A retry with the same ID and payload returns the original receipt. Reuse with a different payload returns 409. Validate waypoint IDs, speed bounds and input types. Return 400 for invalid input, 409 for conflicting movement ownership and 503 when a command requires an offline worker. Include a stable error code and a readable explanation.

## Task lifecycle and failure handling

1. A button, API client or interpreted message submits a typed operation. The backend validates it against the current scene and robot state. An ambiguous destination prompts a question.
2. The executor owns transitions from accepted to running and then succeeded, failed or cancelled. A stop request enters stopping until the worker confirms motion has settled. Record the operator request and measured outcome separately.
3. Stop invalidates outstanding movement requests, including pending AI interpretations submitted before it. Releasing a manual control, losing focus or disconnecting must allow its short velocity lease to expire. Manual takeover requires the current movement task to finish stopping.
4. The UI marks telemetry stale after a proposed one second without a fresh sample and disables movement initiation. Keep Stop available and show when its delivery is unconfirmed. On worker restart, reconcile unfinished commands against the new run ID and record interrupted work. Require a new movement request to resume.
5. Compute success from measured distance, speed and upright posture. Generate status answers and speech from those recorded facts. Report unavailable readings explicitly.

## Delivery and acceptance

| Increment | Deliverable | Acceptance check |
| --- | --- | --- |
| 1. Observe | DRF state and scene endpoints, simulator adapter, map and connectivity state | From a reproducible reset, dashboard coordinates match the raw simulator snapshot. Disconnect the worker and observe stale state within one second. |
| 2. Control | Standing controller, manual movement, Stop and leases | Hold and release a command, then repeat with browser focus lost. The executor withdraws velocity within a proposed 500 ms of the last renewal. Verify measured settling separately. |
| 3. Assign and report | Walking controller integration, waypoint task, cancellation and history | From three headings, reach the marker within 0.25 m and remain upright and stationary for two simulated seconds. A cancelled run yields a cancellation report. Replaying a submission creates one task. |
| 4. Converse | Local Qwen text interface, structured operations, progress answers | Replay the 20-command evaluation from the project plan. Ask for status mid-walk, clarify an unknown target, and press Stop during inference. A late reply cannot restart motion. |
| 5. Speak and integrate | Push-to-talk, playback, API schema and example client | Complete the spoken demo with external network access disabled after setup. Repeat the task flow through the API client. Verify mic denial still permits text, and authenticated browser/API clients see the same outcome. |

Run serializer and lifecycle tests against a simulated worker, integration tests with headless MuJoCo, and browser tests for control release, reconnect and voice fallback. Record model tag, scene/controller version, simulator speed and command-to-acknowledgment latency while rendering and speech are active. The timing values above are initial acceptance targets to validate on the project laptop.
