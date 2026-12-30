# Play over MCP

Run `python -m play apple_out` from the repository root. Choose a different name from `python -m tools.tasks`, or one of the benchmark tasks listed under `hard` in [board.json](https://janosmeny.com/many-hands-clips/board.json). Keep this terminal open. Connect an image-capable MCP client on the same machine to the whole printed HTTP URL as `robot` (from another machine, forward the port with `ssh -N -L PORT:127.0.0.1:PORT HOST`), then send the printed prompt to the model. The server binds to loopback. Treat the URL as private. A remote model service may receive the images and prompt through your client.

Start with `look`. Each tool returns pictures and state. A move takes one to six waypoints in millimetres and degrees, all relative to the wrist pose at the start of that call. Grip widths are in millimetres. With two arms, send left, right or both. The [prompt template](prompt.md) explains the axes.

The first call starts a 15-minute simulation clock. Time spent thinking counts. The rule ends a solved attempt automatically. An early `done` leaves it running. Press Ctrl-C to finish an attempt locally. Results, images and the prompt stay in the printed directory under `out/`.

## Get on the leaderboard

[Sisyphus Bench](https://janosmeny.com/many-hands/#leaderboard) is an eval that is never saturated. The score is the share of its tasks a model has solved. A task not played yet counts as not solved. When the best model solves more than half, the easiest tasks are swapped for ones no model has solved. Play as many of them as you like and add more later.

1. Play a task as above, with the prompt unchanged and without help. One try per task, wins and losses both count.
2. Check it with `python -m play.replay out/FOLDER`. It repeats the recorded moves and says whether the result is the same.
3. Open an issue named after your model. Attach one ZIP with a folder per task that holds its `try.json` and `turns.jsonl`. State the exact model, its thinking strength, the agent program and its settings. Each thinking strength is its own entry.

We replay the moves before a result goes up. Tell us if a fault of the sim spoiled a try. It will not count.
