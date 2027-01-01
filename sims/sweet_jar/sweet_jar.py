"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val/resolve/main/videos/observation.images.top/chunk-000/file-050.mp4#t=1997.167,2042.167 | 1997.167–2042.167 s | Licence: Apache 2.0

XDOF, ABC-130k validation episode 902, 9–54 s. Four scoops, right, middle,
left and right again. Use the working arm. The second arm moves the bins
in the clip. Here the arm can reach them where they stand. Start with
the scoop laid down for pickup. Estimates from the wrist and top views,
assuming a 90 mm jar, 66 mm clear mouth, 72 mm wide aluminium scoop,
and 108 x 192 mm tubs. Approximate the stars and wrapped pieces with
rounded loose candies, one colour per tub. Counts, masses, friction,
and minimum portion (two pieces) estimated.

The fitted demo follows a continuous path. For the saved tool calls,
which stop at waypoints, grasp 14 mm nearer the blade, adjust the
approach to the moving bins and take another pass if the first pink
scoop comes up empty. The three shifted starts finish in four passes.
"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from tools.run import path

BINS = (-.112, 0., .112)
JAR = (-.065, .163)
START = Path(__file__).with_suffix('.npz')
KINDS = ('lemon', 'mint', 'berry')
COLOURS = ((1., .54, .048), (.055, .73, .62), (.97, .11, .29))


def fillings():
    saved = np.load(START)['start'] if START.exists() else None
    for k, (name, x, colour) in enumerate(zip(KINDS, BINS, COLOURS)):
        grain = dict(core=[(0, -(.002 if k == 0 else .001), 0), (0, .002 if k == 0 else .001, 0)],
                     r=.009 if k == 0 else .0095, density=1080., mu=.33,
                     back=.16, roll=.00028, colour=colour, rough=.34)
        fill = dict(n=(91, 100, 100)[k], seed=k, box=((x-.046, .292, .006), (x+.046, .468, .161)))
        if saved is not None:
            fill = dict(start=saved[saved[:, 7] == k, :7])
        yield dict(name=name, grain=grain, **fill)


scene = dict(
    title='Use the metal scoop to fill the clear jar. Scoop from the pink sweets twice and from the green and yellow sweets once each. Get at least two sweets per scoop into the upright jar.',
    task='sweet_jar', exposure=1.,
    objects=[
        dict(name='room', model='room', at=[0, 0, 0]),
        dict(name='table', model='table', at=[0, 0, 0]),
        *[dict(name=n+'_bin', model=('sweet_bin', dict(pink=i == 1)), at=[x, .38, .0002],
               mass=.132, friction=.5) for i, (n, x) in enumerate(zip(KINDS, BINS))],
        dict(name='jar', model='sweet_glass', at=[*JAR, .0002], mass=.24, friction=.42),
        dict(name='lid', model=('flat_jar_lid', dict(r=.04, h=.012)), at=[.054, .112, .0002], mass=.028, friction=.38),
        dict(name='scoop', model='sweet_scoop', at=[.249, .35, .0002], yaw=180, mass=.074, friction=.47),
    ], grains=list(fillings()),
    views=[dict(eye=(.26, -.31, .68), target=(.03, .305, .033), fov=47)],
)


def demo():
    keys = []
    def move(dt, p, a=0, gap=.008):
        rot = Rotation.from_euler('x', a, degrees=True).as_matrix()
        keys.append(((keys[-1][0] if keys else 0)+dt, p, rot, gap))

    def tip(dt, x, y, z, angle):
        rot = Rotation.from_euler('x', angle, degrees=True).as_matrix()
        move(dt, np.array((x, y, z))+rot @ [0, .130, .0265], angle)

    move(0, (.13, .22, .25), gap=.06)
    move(.66, (.249, .386, .12), gap=.045)
    move(.42, (.249, .386, .0265), gap=.045)
    move(.18, (.249, .386, .0265), gap=.045)
    move(.25, (.249, .386, .0265))
    move(.19, (.249, .386, .0265))
    move(.55, (.249, .386, .17))
    for trip, k in enumerate((2, 1, 0, 2)):
        x = BINS[k]
        offset = .046 if trip == 3 else 0.
        depth = (.025, .019, .015, .005)[trip]
        tip(.95, x, .433-offset, .095, 31)
        tip(.43, x, .407-offset, depth, 31)
        tip(.35, x, .351-offset, depth-.002, 21)
        tip(.25, x, .313-offset, depth+.003, 15 if trip == 3 else 11)
        tip(.31, x, .313-offset, .062, -4)
        tip(.43, x, .325, .151, -9)
        tip(.84, JAR[0], .209, .151, -9)
        tip(.23, JAR[0], .209, .127, 0)
        for a in range(6, 55, 6):
            tip(.1, JAR[0], .209, .121, a)
        tip(.32, JAR[0], .209, .121, 54)
        for a in range(45, -1, -9):
            tip(.1, JAR[0], .209, .16, a)
    move(.84, (.23, .35, .19))
    move(.5, (.23, .35, .19))
    return path(keys)


def success(r):
    # Count only pieces ending inside the glass that rode in the scoop.
    # A second helping needs a separate lift out of a bin.
    jar = r.local(r.nodes[-1], 'jar')
    inside = (np.linalg.norm(jar[:, :2], axis=1) < .042) & (jar[:, 2] > .006) & (jar[:, 2] < .109)
    portions = []
    scoop = r.track('scoop')
    rot = Rotation.from_quat(r.states[:, r.index('scoop'), 3:7]).as_matrix()
    lip = scoop + .094*rot[:, :, 1]
    lifted = (lip[:, 2] > .075) & (scoop[:, 2] > .065)
    transitions = np.flatnonzero(np.diff(np.r_[False, lifted, False])).reshape(-1, 2)
    for group in r.e.loose.parts:
        got = np.flatnonzero(inside[group])+group.start
        count = 0
        if len(got) >= 2:
            for start, end in transitions:
                if end-start < 6:
                    continue
                delta = r.nodes[start:end, got]-scoop[start:end, None]
                local = delta @ rot[start:end]
                aboard = ((abs(local[:, :, 0]) < .036) & (local[:, :, 1] > 0)
                          & (local[:, :, 1] < .094) & (local[:, :, 2] > 0)
                          & (local[:, :, 2] < .055))
                carried = aboard.sum(0) >= 6
                if carried.sum() >= 2:
                    count += 1
                    got = got[~carried]
        portions.append(count)
    return dict(upright=r.tilt('jar') < 12 and r.speed('jar') < .035,
                portions=all(a >= b for a, b in zip(portions, (1, 1, 2))),
                in_jar=inside.sum(), **dict(zip(KINDS, portions)))
