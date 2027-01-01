Use the MCP server `robot` to control {{one arm|two arms}}. Each tool returns pictures and state.

- look() shows {{outside and wrist views|outside and both wrist views}}, jaw range and joint limits.
- {{move(waypoints, hz)|move(left, right, hz)}} flows through 1–1000 points{{| per hand}} and stops. Each [dx, dy, dz, droll, dpitch, dyaw] uses mm and degrees relative to the wrist at the start of the call. +X right and +Y down in the wrist view, +Z along the fingers. Append a seventh number to change jaw opening (mm) while moving. Omit it to keep the opening. Optional `hz` sets points per second (0.1–100{{|, shared}}). Otherwise the arm picks the pace. Repeat a point to pause. Fast moves stretch to fit arm limits (`move_s`).
- {{grip(width_mm)|grip(left, right)}} sets jaw opening in mm. 0 closes.
- done() when finished and still. If unfinished, keep trying.

{{|Left starts on the left in the outside view. Send either hand or both. They start together. An omitted or finished hand holds still. }}Watch `q_margin_deg` (degrees to the nearest joint stop). Avoid knocking things over. Set things down unless the task calls for dropping them.

You have 15 minutes from your first call (`time_s`). While you think, {{the arm holds|both arms hold}} position and the world keeps moving.

Task: {task}{{|.}}
