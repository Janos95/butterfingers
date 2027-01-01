"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0035/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2618.92,2637.02 | 2618.92–2637.02 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K, episode 0035_144. The right hand reaches into
the open washer, pulls out a cream bundle over the seal and deposits it in
the round hamper to the left. The left hand does not handle the load.
Scale estimated from a 595 mm washer. The folds and number of layers are
obscured. Modelled as a single bunched terry towel. Hamper dimensions,
mass and position estimated. Motion scripted.
"""
from pathlib import Path

import numpy as np

from engine.materials import hinge, loose
from engine.soft import grid
from tools.run import path

SIZE, STEP = (.60, .24), .020
BASKET = (-.34, -.29, -.4798)


def folds():
    u, v = grid(SIZE, STEP)[0].T
    i = np.rint((u+.30)/STEP)
    return np.column_stack([.025+.006*(i-15), .225+v,
                            -.186+np.sqrt(STEP**2-.006**2)*(5-abs(i%10-5))])


saved = Path(__file__).with_suffix('.npz')
start = np.load(saved)['start'] if saved.exists() else folds()
scene = dict(
    title='Pull the cream laundry out of the open washer, put it completely inside the round basket and let go.',
    task='unload_washer', start_over='path first', floor=-.48, exposure=1.5,
    objects=[
        dict(name='washer', model=('midea_washer', dict(lip=(.009, .020))), at=[0, 0, -.48],
             joints={'door': {**hinge(3., .49, 'stiff'), 'angle': 112.}}),
        dict(name='basket', model='laundry_hamper', at=BASKET, **loose('plastic', .82)),
        dict(name='room', model='loft', at=[0, 0, -.48]),
    ],
    sheets=[dict(name='laundry', stuff='terry', size=SIZE, grid=STEP, start=start, colour=(.93, .86, .69))],
    views=[dict(eye=(-.58, -1.40, .47), target=(-.11, -.08, -.09), fov=53),
           dict(eye=(.02, -.79, .36), target=(0, .13, -.095), fov=39),
           dict(wrist=1)],
)


def demo():
    def tilt(deg):
        a = np.radians(90-deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    reach, lift, down = tilt(47), tilt(33), tilt(72)
    c, s = np.cos(np.radians(14)), np.sin(np.radians(14))
    reach = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ reach
    p = (.018, .185, -.211)
    drop = (-.376, -.30, -.126)
    return path([(1.3*t + (.28 if t >= 2.12 else 0) + (.30 if t >= 6.32 else 0), p, r, w) for t, p, r, w in [
        (0, (-.09, -.23, .075), tilt(36), .072),
        (.72, (0, .008, -.005), tilt(23), .072),
        (1.52, p, reach, .072),
        (1.77, p, reach, .072),
        (2.12, p, reach, 0),
        (2.34, p, reach, 0),
        (2.96, (.005, .120, -.098), lift, 0),
        (3.58, (0, -.060, .028), tilt(14), 0),
        (4.18, (-.028, -.258, 0.235), tilt(43), 0),
        (5.18, (-.376, -.30, 0.235), down, 0),
        (5.72, drop, down, 0),
        (5.97, drop, down, 0),
        (6.32, drop, down, .074),
        (6.58, drop, down, .074),
        (7.25, (-.376, -.33, .085), down, .074),
        (7.6, (-.376, -.33, .085), down, .074),
    ]])


def success(r):
    cloth = r.sheet('laundry')
    p = r.local(cloth.p, 'basket')
    inside = (np.linalg.norm(p[:, :2], axis=1) < .148+.104*p[:, 2]) & (p[:, 2] > 0) & (p[:, 2] < .346)
    return dict(in_basket=inside.all(), supported=cloth.touches('basket'),
                released=cloth.let_go(), still=cloth.still() < .005, fraction=inside.mean())
