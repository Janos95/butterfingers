# Many Hands

A collaborative effort to build high-quality robot simulations from real demonstrations, using a custom physics engine and renderer. **[See all sims](https://janosmeny.com/many-hands/)**

[![Number of sims so far](https://img.shields.io/github/directory-file-count/Janos95/many-hands/sims?type=dir&style=for-the-badge&label=sims%20so%20far&labelColor=1d1603&color=ffd95a)](https://janosmeny.com/many-hands/)
[![Benchmark tasks](https://img.shields.io/endpoint?url=https%3A%2F%2Fjanosmeny.com%2Fmany-hands-clips%2Fhard.json&style=for-the-badge&labelColor=1d1603&color=ffd95a)](https://janosmeny.com/many-hands/#leaderboard)

![A real robot puts a lid on a pot, then the simulated copy does it, and the view zooms out to hundreds of other sims](docs/zoom.avif)

## Add physics in two files

Say a task needs a rubber band. The first file, `engine/features/band/band.py`, names the numbers a scene can set:

```python
from engine.features import PairForce, Field

effect = PairForce(Field('band_k', 'N/m', positive=True), Field('band_end', 'm'),
                   extra=(Field('band_length', 'm', default=0),))
```

The second, `engine/features/band/band.h`, is the force:

```cpp
D void band(PairForce &pair, const Band &p) {
    V x = pair.a.p, y = pair.b*v3(0, 0, p.band_end);   // the two ends, in world space
    float stretch = len(y-x) - p.band_length;
    if (stretch > 0) pair.pull(x, y, p.band_k*stretch, p.band_k);
}
```

Run `bash engine/build.sh`, then give one object in a scene `band_k=20, band_length=.1` and another `band_end=0`. The band now pulls both of them, and works together with contacts, joints and the robot's grip in one solve on the GPU.

Forces on a single body or along a joint work the same way. For anything else, edit the engine itself. **[How to add physics](docs/PHYSICS.md#add-a-physical-effect)**

## Add a sim in two files

A sim is **one Python file** with the scene, the motion and one yes/no rule. This is a complete one, `sims/lift_case/lift_case.py`:

```python
"""Source: https://archive.org/details/gov.ntis.ava20905vnb1 | 39.40–40.46 s | Licence: Public Domain"""
import numpy as np
from engine.materials import loose
from engine.success import between
from tools.run import path

scene = dict(
    title='Lift the orange rescue case by the handle', task='lift_case',
    objects=[dict(name='case', model='rescue_case', at=[0, .45, .0703], **loose('plastic', 2.65)),
             dict(name='shelf', model='rescue_shelf', at=[0, .31, 0]),
             dict(name='table', model='table', at=[0, 0, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.26, -.77, .49), target=(0, .32, .21), fov=51)])

def demo():                                # seconds, position, rotation, jaw gap
    turn = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    return path([(0.0, (0, .45, .35), turn, .074),
                 (1.0, (0, .45, .253), turn, .074),
                 (1.5, (0, .45, .253), turn, .022),
                 (3.0, (0, .43, .36), turn, .022),
                 (4.0, (0, .43, .36), turn, .022)])

def success(r):                            # one yes/no rule
    return dict(lifted=r.points('case')[:, 2].min() > .12,
                held=between(r, 'case', r.states[-1]))
```

Then make the **second file**, the path of the robot arm, and check it.

```sh
python -m tools.retarget lift_case   # fits a Franka arm to the motion, writes lift_case.npz beside it
python -m tools.check lift_case      # should say "solved", and remind you of the credits
```

**[Build your first sim](CONTRIBUTING.md#your-first-sim)** from a video of your own, or [pick a task from the list](docs/TASKS.md). The [full version](sims/lift_rescue_case/lift_rescue_case.py) of this one has the size estimates and a stricter rule.

## Contribute

[What gets merged](CONTRIBUTING.md) covers four kinds of changes.

- **Add a sim** using [existing physics](docs/PHYSICS.md).
- **Add a sim with [new physics](docs/PHYSICS.md#add-a-physical-effect)** for a motion the engine cannot handle yet.
- **Speed up a sim** from the [slow scenes](docs/PHYSICS.md#slow-scenes).
- **Fix a sim** that looks or behaves wrong.

**Or let an agent do it.** Point any coding agent at [AGENTS.md](AGENTS.md), on your computer or in the cloud from your phone. The cloud machine needs internet access to load the videos.

> Read https://github.com/Janos95/many-hands/blob/main/AGENTS.md and make a sim.

It offers you a few moments from real videos to choose from, or takes a clip of your own. We only take sims that the model which built them can't solve, so expect some work.

## Install and replay

You need Linux or a Mac with Apple silicon, Python 3.10 to 3.12 and a C++ compiler. **No graphics card needed.** With an NVIDIA card, CUDA (tested with 12.8) and `g++-14` the same build runs on the card, which is much faster for pictures and for many copies at once.

```sh
git clone https://github.com/Janos95/many-hands.git
cd many-hands
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash engine/build.sh              # for the card if there is one, otherwise for the processor
python -m tools.check apple_out   # should say "solved"
python -m tools.tasks             # lists all sims
```

## Play

Run `python -m play apple_out`. Connect a local MCP client to the printed URL as `robot` and give the printed prompt to an image-capable model. See [play](play/README.md) or [Python batches](docs/INTERFACE.md).

The hardest sims form **[Sisyphus Bench](https://janosmeny.com/many-hands/#leaderboard)**, an eval that is never saturated. When a model solves more than half, the easiest tasks are swapped for ones that both Opus and Astra failed in our own runs. [Add your model](play/README.md#get-on-the-leaderboard).

The [licence](LICENSE) covers original code. Each sim, its shapes and paths carry the terms of their sources. **Some are non-commercial.** See [credits](CREDITS.md).
