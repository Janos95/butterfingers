"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Organize_The_Tweezer_Set/resolve/main/videos/observation.images.head_stereo_left/chunk-000/file-000.mp4#t=41,57 | 41–57 s | Licence: Apache 2.0

Unitree Robotics, episode 0, last two pairs into the tool roll, blunt ends first.
Estimated from a 120 mm pair: 9 mm grip, 24 mm pitch, 12 mm webbing, 260 by 198 mm roll.
Estimated masses, friction and elastic properties. The loaded roll is a loose mat
with the stowed pairs fixed in it. The right hand steadies the far corner.
The two remaining loops share one strip
with a tack at each end of the middle seam. The tweezers are rigid in their open
shape as the gripper takes the edges. Layout squared to the table for this view.
"""
import numpy as np

from engine.materials import SHEETS, loose
from engine.soft import grid
from tools.run import path

ROLL = np.array([.065, .055, 0.])
PAIRS = [('first', -.145, -.005, -16), ('second', -.205, .020, -7)]
PITCH = .024


def loops():
    # Two arches of webbing with a shared stitched valley, formed over the tools.
    p, tri = grid((.048, .012), .004)
    x, y = p.T
    z = .00265 + .00335*np.minimum(1, (12-abs((x*1000+24) % 24-12))/6)
    pins = np.flatnonzero((abs(x) > .023) | ((abs(x) < .001) & (abs(y) > .005)))
    web = dict(SHEETS['denim'], weight=.55, along=850., across=1600., shear=130.,
               half=.0006, core=.0002, bends=.002, bend=(2e-5, 2e-5), stuck=0.,
               rub=(0., 0., 0.), fold=0.)
    return dict(name='loops', stuff='elastic', strip=web, net=(np.c_[x, y, z], tri),
                at=ROLL+[PITCH, 0, 0], stitches=dict(roll=pins), colour=(.95, .35, .08))


scene = dict(
    title='Steady the roll and slide the two loose pairs of tweezers blunt end first under the two empty orange loops, one per loop. Leave both in line with the stored tools and let go.',
    task='tweezers_in_roll', hands=2, exposure=1.,
    objects=[*[dict(name=n, model='precision_pair', at=[x, y, .0001], yaw=a,
                    **loose('metal', .015)) for n, x, y, a in PAIRS],
             dict(name='roll', model='open_tweezer_case', at=ROLL, mass=.24, friction=.6),
             dict(name='table', model='table', at=[0, -.19, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[loops()], physics=dict(substeps=4, searches=3),
    views=[dict(eye=(-.060, -.340, .52), target=(-.025, .025, .0), fov=39),
           dict(eye=(.155, -.270, .145), target=(.075, .04, .008), fov=35)])


def success(r):
    strip = r.sheet('loops').p.reshape(13, 4, 3)
    ok = []
    for n, *_ in PAIRS:
        rot, origin = r.frame(n)
        # At both edges of the loop, the whole handle must run under the webbing.
        slots = []
        for i in (0, 6):
            local = (strip[i:i+7]-origin) @ rot
            under = rot[1, 1] > .94 and rot[2, 2] > .94
            for row in (local[:, 0], local[:, -1]):
                for x in (-.0045, 0., .0045):
                    y, z = [np.interp(x, row[:, 0], v) for v in row[:, 1:].T]
                    top = np.interp(y, [-.030, .015, .042], [.0068, .004, .0024])
                    under &= row[0, 0] < x < row[-1, 0] and .003 < y < .034 and z > top
            slots.append(under)
        ok.append(slots)
    return dict(threaded=bool((ok[0][0] and ok[1][1]) or (ok[1][0] and ok[0][1])),
                released=r.released('first', 'second', 'roll'),
                still=all(r.speed(n) < .03 for n, *_ in PAIRS))


def demo():
    keys = []
    for i, (_, x, y, angle) in enumerate(PAIRS):
        a = np.radians(angle)
        pick = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        start = np.array([x, y, 0]) + pick @ [0, -.018, .0091]
        end = ROLL + [(i+.5)*PITCH, -.036, .0114]
        def key(t, pos, gap, turn=np.eye(3)):
            keys.append((t+6*i, pos, turn, gap))
        key(0, start+[0, 0, .095], .035, pick)
        key(.65, start, .035, pick)
        key(.81, start, .035, pick)
        key(1.13, start, .006, pick)
        key(1.35, start, .006, pick)
        key(1.85, start+[0, 0, .06], .006, pick)
        key(2.8, end+[0, -.064, .06], .006)
        key(3.35, end+[0, -.064, 0], .006)
        key(3.55, end+[0, -.064, 0], .006)
        key(4.25, end, .006)
        key(4.45, end, .011)
        key(4.55, end, .011)
        key(4.9, end+[0, 0, .07], .011)
    key(5.3, end+[0, 0, .09], .028)
    # Hold the far right edge against the table while the left hand inserts both tools.
    point = ROLL + [.099, .074, .0109]
    brace = path([(t, point+[0, 0, z], np.eye(3), .005)
                  for t, z in [(0, .095), (.88, 0), (10.66, 0), (11.30, .095)]])
    return np.concatenate([brace, path(keys)], axis=1)
