"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-18/Tue_Jul_18_22%3A34%3A51_2023/recordings/MP4/23404442.mp4 | 0–8.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Clip the small spring clamp to the edge of the towel.
Recording: DROID IRIS+226b9f35+2023-07-18-22h-34m-51s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0), "Clip the peg on the towel".

In the video: 2.4 s the jaws take the lying clamp by its handles, 13 mm apart, which opens its tips; it is carried to the towel, whose edge stands up in an arch on this side, and is let go at 7.8 s; the clamp stays on the cloth.

Measured with both room cameras (rays meet within 9 mm): the counter 20 mm below the arm's foot and turned by 29 degrees, clamp 58 mm long, handles 21 mm apart, where it lies and points, corners of the towel, mouth of the arch, bottles.
Guessed: friction of the vinyl dip (.6), the clamp's force (10 N at the tips when shut, 14 N wide open: usual for this size), all weights, sheet steel 1 mm.
STAND-IN: the towel is one layer of .27 x .20 m of thin terry (353 g/m2) with one arch; the real one is larger, folded several times, and its arch stands higher.
THE PATH IS OURS. It passes twice alike and with four rests of 10 s; doing nothing and 25 mm beside fail; with the hand up to 1, 2, 4 mm off 10, 9, 7 of 16 pass. Of 32 other ways with small changes 16 passed, 10 with rests: much is luck.
KNOWN FAULT: while the clamp is pushed onto the cloth (7.79 s) it turns over in the jaws and something overlaps by 5 mm for two hundredths of a second; most other ways do the same. Not found out what.
"""
from pathlib import Path

import numpy as np

from engine.materials import SHEETS, hinge, loose
from engine.soft import grid

TOP, YAW, CORNER = -.020, 28.7, (.105, .372)
CLAMP, POINTS = (.3745, .1245), 124.                     # its rivet, and where its tips point
TOWEL, RIDGE = (.4392, .3372), 70.                       # middle of the towel; the arch runs along this direction, its mouth on the near side
SIZE, NET = (.27, .20), .0100


def arch(high=.030, wide=.040, at=.02):
    """The towel flat on the counter but for one arch along its y."""
    p, half = grid(SIZE, NET)[0], SHEETS['terry']['half']
    x = np.linspace(-.3, .3, 6001)
    z = np.where(abs(x) < wide/2, high*.5*(1+np.cos(2*np.pi*x/wide)), 0)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))]); s -= np.interp(0, x, s)
    u = p[:, 0]-at
    a, q = np.radians(RIDGE-90), np.stack([np.interp(u, s, x)+at, p[:, 1], np.interp(u, s, z)+half*.985], 1)
    return np.stack([TOWEL[0]+np.cos(a)*q[:, 0]-np.sin(a)*q[:, 1], TOWEL[1]+np.sin(a)*q[:, 0]+np.cos(a)*q[:, 1], TOP+q[:, 2]], 1)


_file = Path(__file__).with_suffix('.npz')
START = np.load(_file)['start'] if _file.exists() else arch()
scene = dict(
    title='Clip the small spring clamp to the edge of the white towel, so that it stays on the cloth', task='clamp_on_towel', exposure=1.7,
    objects=[
        dict(name='clamp', model='spring_clamp', at=[*CLAMP, TOP+.0065], yaw=POINTS, **{**loose('plastic', .014), 'friction': .6}, joints={'leg': hinge(.009, .03, friction=.003, damping=.0006, stiffness=.21, rest=-1.2, mu=.6)}),
        dict(name='bottles', model='clamp_bottles', at=[*CORNER, TOP+.0002], yaw=YAW),
        dict(name='kitchen', model='stone_kitchen', at=[*CORNER, TOP], yaw=YAW),
        dict(name='room', model='pipette_room', at=[0, 0, -.17]),
    ],
    sheets=[dict(name='towel', stuff='terry', size=SIZE, grid=NET, start=START, colour=(.90, .90, .88))],
)


def tips(r, i=-1):
    """Millimetres between the clamp's tips."""
    a = np.arctan2(*(r.frame('clamp', i)[0].T @ r.frame('clamp/leg', i)[0][:, 0])[[1, 0]])
    return 1e3*.025*2*np.sin(abs(a)/2)


def success(r):
    c, h = r.frame('clamp')[1], r.frame('hand')[1]
    p = r.points('clamp')
    return dict(cloth_between=.35 < tips(r) < 9, still=r.speed('clamp') < .03, released=np.linalg.norm(p-h, axis=1).min() > .02, on_the_counter=p[:, 2].max() < TOP+.10 and p[:, 2].min() > TOP-.004, tips_mm=tips(r), high_mm=1e3*(c[2]-TOP))
