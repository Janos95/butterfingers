# Turn a video into a robot sim

Someone pointed you here so that you add a sim to Many Hands: a short clip of real handling, rebuilt as a physics scene that a robot arm solves. You can do all of it yourself, from the video to the pull request. No graphics card is needed.

**The job is done when** the scene clearly shows the same task as the video, `python -m tools.check NAME` says `solved`, a fresh copy of you has tried the task, and a pull request is open.

## 1. Set up

```sh
git clone https://github.com/Janos95/many-hands.git && cd many-hands     # your fork, if you have one
python3 -m venv .venv && source .venv/bin/activate                       # Python 3.10 to 3.12
python -m pip install -r requirements.txt && mkdir -p out
bash engine/build.sh                      # uses an NVIDIA card if there is one, otherwise the processor
python -m tools.check lift_rescue_case    # should say "solved"
```

If downloads are blocked, ask for internet access to be switched on for this environment. Don't build a scene from memory or from a title.

## 2. Offer three moments

**Were you given a clip?** Use it and go on with step 3. Otherwise don't ask the person to look for one. Find three yourself and let them pick.

1. Take them from [docs/TASKS.md](docs/TASKS.md), from the "Hard" groups that work with today's physics, or find new ones in [the same sources](docs/TASKS.md#where-to-find-more). Choose three that differ in what is handled and how.
2. Leave out what exists already (`python -m tools.tasks`) or is taken by an open pull request or issue (`curl -s 'https://api.github.com/repos/Janos95/many-hands/issues?state=open'` lists both. Searches can miss new ones).
3. Watch each one before you offer it. Is the action visible from start to end, and is it hard to *handle*, so that you would expect to fail at it yourself? One move of one stiff thing usually turns out too easy, even when the fit is narrow: agents packed seven boxes into a tray and hung a mosquito coil on its hook at the first try. The same goes for a single fold, for cloth that only has to be moved or spread and for one part that snaps in. What agents failed at: thin sheets to be pinched or pulled out, fastening a part that the other hand has to hold, and many small pieces in a row where each can undo the last.
4. Show the three with a picture or a link, one sentence on what happens and one on what makes it hard. Say which you would take. Then wait for the answer.

Cut pieces out of long online videos without downloading them whole. On Hugging Face replace `/blob/` with `/resolve/` in the link. If the link leads to a whole dataset, the files in `meta/episodes/` usually say which video an episode is in and at which second it starts.

```sh
ff=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$ff" -ss 0.6 -t 7 -i "$VIDEO" -c copy out/clip.mp4
"$ff" -i out/clip.mp4 -vf fps=2,scale=400:-1,tile=4x4 -frames:v 1 out/clip.jpg
```

## 3. Build it

Look closely at start, first contact, middle and end. Note what moves, what holds it, how large things are and what "done" looks like. Then follow [Your first sim](CONTRIBUTING.md#your-first-sim) step by step. Start from the finished sim that is closest to yours and reuse models from `models/`. Look at a picture after every change of the scene.

Show the whole action with its hard part. Where the person needs both hands, use two arms and leave the things lying and turned as they are in the video. A fixture that makes it work with one arm usually takes the hard part away. Keep soft things soft and everything at its real size, and start with the hands clear of what they will touch.

On four processor cores a picture takes about 30 seconds, fitting the arm two to seven minutes and a film one to five, and up to an hour for cloth, paper, grains and long motions, even with a graphics card. Run these in the background if your shell cuts commands off, one at a time.

- Missing a shape? [Make it](CONTRIBUTING.md#new-shapes).
- Missing physics? [Add it](docs/PHYSICS.md#add-a-physical-effect), don't fake it.
- The robot drops it? Fix the grip, the motion or a wrong size. Never loosen the rule and never add hidden helpers.

## 4. Try to solve it yourself

We aim for sims that the model which built them cannot solve, and the try also shows what is still wrong with yours. Start `python -m play NAME` in the background. It prints an address and a prompt. Give both to a fresh copy of yourself, a subagent that knows nothing about the scene, and tell it to use nothing but the four tools and not to open any files. Without MCP it can use [`python -m play.call`](play/call.py). It gets one honest try of 15 simulated minutes. Without a graphics card that takes about 20 minutes of real time, and with cloth it can take hours, so let it run in the background. `try.json` in the folder that `play` prints says whether it solved the task. Then stop `play` with Ctrl-C.

- **It fails.** Look at the pictures in `out/`: did it fail at handling, or because the text was unclear or the sim was wrong? Repair the last two and try again. Keep `try.json` and `turns.jsonl`.
- **It solves the task.** Did you leave out something that the video shows, such as the second hand or the step before or after? Then take it in and try again. If not, hand it in all the same and say so. Keep the two files here too. Never make it harder with things that are not in the video, tighter tolerances or vague instructions.

## 5. Compare and hand in

1. Make the film of your sim and put its frames next to the video's. Go through [REVIEW.md](REVIEW.md) and fix every zero.
2. Show the person you work for the comparison, the check result, how the try failed and what you had to estimate.
3. [Open the pull request](CONTRIBUTING.md#checks-and-pull-request) if they agree.

## Rules

Commit `sims/NAME/NAME.py`, its solution `sims/NAME/NAME.npz`, the row in [CREDITS.md](CREDITS.md) and every new file under `models/` that the scene needs. Keep credentials, videos and machine paths out of Git. For new physics, a speedup or a fix, use the command in [the merge table](CONTRIBUTING.md) and report its result.
