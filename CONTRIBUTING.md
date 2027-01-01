# What gets merged

| Kind | Good enough when | Command to run |
| --- | --- | --- |
| New sim, existing physics | Meets all five conditions and passes [review](REVIEW.md) | `python -m tools.check NAME` |
| New sim, new physics | Same five and review. No scene-specific engine code. Use the shared solver where possible. | `python -m tools.check NAME @quick` |
| Speed up a sim | Show seconds for three runs each way on the same otherwise idle card or processor, and say which. Preserve shapes, rule, masses, friction and solver tolerances. | `python -m tools.check NAME` (append `@quick` for engine changes) |
| Fix a sim | Show before and after against a video timestamp or picture. Never ease the task to pass. | `python -m tools.check NAME` (append `@quick` for engine changes) |

**Every script your change can affect must still solve.** For engine changes contributors check their scene and `@quick`. Maintainers run `python -m tools.check @all -j 4 --resume out/replay` before merging. Anyone can run it.

## Five conditions for a new sim

1. Give a real video link, time range and licence in the opening docstring. Add a row linking the scene, creator, source and terms in [CREDITS.md](CREDITS.md). Stated non-commercial terms are fine.
2. Physically accurate. Nothing is faked, and sizes, masses and friction are plausible.
3. One yes/no rule describes the task and starts false.
4. Commit tool calls that solve all four starts.
5. The model that built it has tried it. A fresh copy that knows nothing about the scene gets [one try](AGENTS.md#4-try-to-solve-it-yourself). Attach its `try.json` and `turns.jsonl` to the pull request. Built by hand? Use any strong model. We aim for sims it cannot solve, and those can join the benchmark. One that it solves is welcome too, as long as it is more than picking up one stiff thing and putting it down. We have plenty of those.

We merge a new sim using existing physics when it meets all five conditions and passes [REVIEW.md](REVIEW.md). It must clearly show the same task as the video and score at least 1 on every point.

**Not needed** — a robot test, polished looks, extra test files, a write-up or exact measurements. Mark estimates. Real trials are welcome and earn “tested on a real robot” in the header and credits.

**Will be sent back** — invented scenes without a video, hidden collision shapes, helper forces, shaped rewards, rules loosened to pass, tasks made hard by anything the video does not show or sources that forbid this use.

## Your first sim

No video yet? [Pick one of these tasks](docs/TASKS.md). Work through these after [setup](README.md#install-and-replay). `NAME` is a new lowercase name.

1. **Copy a working sim.** `git switch -c sim/NAME`, `mkdir sims/NAME`, then copy [green_cup_off_tray.py](sims/green_cup_off_tray/green_cup_off_tray.py) to `sims/NAME/NAME.py`. Replace header, title, task (any unique text), objects and views.
2. **Look at the start.** `python -m tools.run NAME --look out/start.png`
3. **Let it settle.** `python -m tools.run NAME -v --until 1` with the hand still away shows whether things stay where you put them. If one slides or leans over, write its resting pose into the scene before you plan the grip.
4. **Try your motion.** `python -m tools.run NAME -v` plays the editable `demo()` with a loose hand and prints about 45 rows of positions and contact forces. `MESH_HAND=franka_hand` in front of it gives the loose hand the fingers of the Franka, which matters when they push from the side or reach into something narrow.
5. **Fit the Franka.** `python -m tools.retarget NAME` fits the Franka and saves its calls in `sims/NAME/NAME.npz`. Short motions of stiff things take about one minute with a graphics card and two to seven without, cloth, paper and long motions up to an hour. Repeat it after every change of motion. A failed fit leaves the old file in place. If the loose hand passes and the arm doesn't, look for its palm hitting something. It is much wider than the fingers, about 10 cm to either side.
6. **Check.** `python -m tools.check NAME` must say solved on the original and three 0.02 mm shifts of the first move. It prints what each path missed. If only some of the four pass, something hangs by a hair. Find out what, and improve the grip or the motion. A pass can still hide a hand that leans on something, so read "hand off by … at worst" in the output of the fit. "Newton limit warnings" in `tools.run` are fine when the check says solved. Cloth can give hundreds.
7. **Compare with the video.** `python -m tools.run NAME --arm --film out/film` writes `NAME.mp4` and six stills in `NAME.png`. It also prints when the grip starts. Without a graphics card the film is smaller, 5 frames per second, and takes a minute or two. [REVIEW.md](REVIEW.md) says what to look for.

**Objects.** Use metres, kg, Z up and yaw in degrees (radians for sheets). Omit mass for fixed objects. `room` and `table` at `[0,0,0]` give light, a floor and a tabletop at Z = 0. Sizes come from the video. Scale against a known edge at the same depth. With no known edge, state what you assumed. This prints where a model starts and ends in its own frame:

```sh
python -c "
from engine.compile import load_model; from models import path
for n in load_model(path('mug'))[0]:
    p = n['pos'].reshape(-1, 3) @ n['r'].T + n['t']; print(n['name'], p.min(0), p.max(0))"
```

**Motion.** `path` takes keys of `(seconds, point between the fingertips, rotation, gap in metres)`. `np.eye(3)` points the fingers down and closes along X. `np.array([[0,-1,0],[1,0,0],[0,0,1]])` closes along Y. The gap opens to 0.08 m. The pads are 18 mm wide and reach 9 mm past the point, the palm sits 37 mm behind it. Corners are rounded over 0.12 s, so repeat a pose for at least 0.24 s to stop fully. For two arms put `hands=2` in the scene and return `np.concatenate([path(first), path(second)], axis=1)`. Both paths must end at the same time.

For a numeric replay with `tools.run.play`, use `e = patient(name, bake=None)` (`from engine import patient`). Skipping the lighting is much faster on a CPU. Call `e.close()` when done.

For an object held at the start, set `holding` to the initial jaw gap in metres. Use `squeeze` for a tighter target during reset (metres, `[right, left]` for two hands).

**Rule.** `success(r)` returns yes/no answers that must all hold at the end and must not all hold at the start. Numbers are only printed. Take tolerances from the video. [`r`](tools/run.py) is the replay, and [success.py](engine/success.py) has more tests.

```python
def success(r):
    p = r.points('cup', 'tray')                   # every point of the cup, seen from the tray, at the end
    start = r.points('cup', 'tray', i=0)          # the same at the start
    return dict(lifted=p[:, 2].min() - start[:, 2].min() > .05,
                held=between(r, 'cup', r.states[-1]),  # from engine.success import between
                steady=r.speed('cup') < .05)           # m/s over the last half second
```

For a thing that is put down use `r.released('cup')` in place of `held`.

### New shapes

Skip this if the included models are enough. Follow [block](models/basic.py): a function in `models/NAME.py` marked `@K.model` that returns closed solids. [kit.py](models/kit.py) has the solids and colours. The scene uses the function's name.

```sh
python3.13 -m venv .venv-models   # no 3.13? python -m pip install uv && uv venv --seed --python 3.13 .venv-models
.venv-models/bin/python -m pip install bpy==5.2.6 pillow scipy numpy   # about 400 MB
sudo apt install libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 libxxf86vm1 libxfixes3   # only on a Linux without a desktop
.venv-models/bin/python -m tools.models --sims NAME
```

Blender may print `ERROR` for Draco and MeshOptimizer. Neither is needed. It worked if your shapes are listed as all closed. To inspect a model in Blender, run `python -m tools.models --export mug mug.glb`.

## Checks and pull request

Rebuild after engine changes with `bash engine/build.sh`. `@quick` runs ten scenes in a few minutes. Grain changes also need `python -m tools.check chickpeas_to_bowl` (13 minutes), thread changes `python -m tools.check plate_screwed_down` (2 minutes).

For a speedup compare **Replay s** without `--resume`. It leaves out setup and judging. [Slow scenes](docs/PHYSICS.md#slow-scenes) and [wanted physics](docs/PHYSICS.md#wanted-physics) are good places to start.

Go through [REVIEW.md](REVIEW.md) before you open the pull request.

Leave out recordings, secrets and machine paths.

```sh
git add CREDITS.md sims/NAME
git add models/NAME.py models/shapes models/textures   # only for new shapes
git add engine/features/NAME                           # only for a new physical effect
git status                    # only your files?
git commit -m "Add NAME"
git push -u origin sim/NAME
```

Open a pull request to main with results or say what you could not run.
