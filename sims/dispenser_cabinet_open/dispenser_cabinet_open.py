"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0086/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17000.400,17010.520 | 17000.400–17010.520 s | Licence: CC BY 4.0

Open the lower cabinet door of the white water dispenser, right hand. Recording: hifi4_open_the_water_dispenser_cabinet__0086_1179.

The right jaw reaches around the right free edge of the 26.8 mm thick lower cabinet door at 2.6-3.3 s and hooks it open 97 deg
around its left vertical hinge through 6.0 s (single-jaw hook, pinch 0 N: nothing is squeezed between the jaws, which stay wider
than the 26.8 mm door at 47.8 mm during 2.4-3.2 s and 37.9 mm during 3.3-4.5 s — both 0.0 mm from the recorded jaw width — down to
29.4 mm at release), then lifts cleanly away.

Measured: right-jaw circle fit on 3.4-5.8 s gives hinge (0.1750, 0.4531), radius 280.8 mm, RMS 0.52 mm, yaw -34.7 deg, swing 95 deg;
model white_water_dispenser matches the 279.5 mm door width and recessed upper head (thickness 26.8 mm, z in 46-366 mm).
Physics: hinge(mass=0.9, width=0.280, kind='plain') from engine/materials.py.
Guesses: floor jug positions and background room walls.
"""
from math import cos, radians, sin

import numpy as np

from engine.materials import hinge

YAW, HINGE = -34.7, (0.1750, 0.4531)


def spot(x, y, z=0.):
    """A place given in the frame of the dispenser: x along its front, y into the wall."""
    a, x, y = radians(YAW), x + 0.1350, y - 0.0147
    return [float(HINGE[0] + x * cos(a) - y * sin(a)), float(HINGE[1] + x * sin(a) + y * cos(a)), float(z)]


jug = 'water_jug', dict(r=.125, height=.43)
scene = dict(
    title="Open the water dispenser's cabinet at least 55 degrees",
    task='hifi4_open_the_water_dispenser_cabinet__0086_1179',
    exposure=1.2,
    objects=[
        dict(name='dispenser', model='white_water_dispenser', at=spot(0, 0), yaw=YAW,
             joints={'door': hinge(mass=0.9, width=0.280, kind='plain')}),
        dict(name='jug_a', model=jug, at=spot(-.42, .12), yaw=30),
        dict(name='jug_b', model=jug, at=spot(-.55, .36), yaw=80),
        dict(name='jug_c', model=jug, at=spot(.55, .10), yaw=-20),
        dict(name='room', model=('induction_loft', dict(x0=-1.6, x1=2.4, y0=-2.8, y1=.55, floor='planks', back='white', left='white')),
             at=spot(0, 0), yaw=YAW),
    ],
    views=[
        dict(eye=(0.70, -0.55, 0.92), target=(0.28, 0.35, 0.30), fov=56),
        dict(eye=(-0.35, -0.45, 0.85), target=(0.28, 0.35, 0.30), fov=56),
    ],
)


def success(r):
    q = r.angle('dispenser/door')
    return dict(
        hand_clear=float(np.linalg.norm(r.points('dispenser/door') - r.frame('hand')[1], axis=1).min()) > .05,
        open=q > 55,
        still=abs(q - r.angle('dispenser/door', -50)) < 1.0,
        released=r.distance('hand', 'dispenser/door') > .15,
        door_deg=q,
    )
