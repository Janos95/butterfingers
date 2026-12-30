"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0301/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10310.040,10326.240 | 10310.040–10326.240 s | Licence: CC BY 4.0

Push the front grey dining chair under the white marbled dining table (session 0301). Recording: hifi4_push_the_dining_chair_under_the_dining_table__0301_692, right hand.

A light grey cloth upholstered dining chair with black metal legs stands pulled out beside a white marbled dining table on a
dark green epoxy floor, with a second grey chair across the table. The right hand reaches onto the top backrest rim at 5.5-6.0 s
(jaw gap 34.6 -> 28.3 -> 31.8 mm), pushes and guides the chair ~35 cm under the table (-x) through 13.5 s, opens cleanly at
14.0 s, and retracts.

Measured: backrest grip position, flat z (-0.742 +/- 0.009 m) and 35 cm push extent directly from w150-w338; backrest thickness
33.6 mm (rim=0.0168) from recorded 32-35 mm jaw gap. Floor set at z=-0.74 (TABLE_Z=0.785) below retarget's -0.45 threshold.
Physics: loose('cloth', 5.5, glide=GLIDE) from engine/materials.py (cloth upholstery in jaws, GLIDE=0.15 floor glides on epoxy).
Guesses: chair mass (5.5 kg), exact table size and room walls.
"""
import numpy as np

from engine.materials import GLIDE, loose

FLOOR = -.74
CHAIR_AT = (.516, .051)
YAW = -105.
TABLE_AT = (-.58, .02)

scene = dict(
    title='Push the front grey dining chair at least 25 cm in toward the white table',
    task='hifi4_push_the_dining_chair_under_the_dining_table__0301_692',
    exposure=1.0,
    real={'chair': 0.0},
    objects=[
        dict(name='chair', model=('dining_chair_grey', dict(rim=.0128)),
             at=[*CHAIR_AT, FLOOR + .0002], yaw=YAW, **loose('cloth', 5.5, glide=GLIDE)),
        dict(name='table', model=('veined_table', dict(size=(.95, 1.45), r=.05)), at=[*TABLE_AT, 0.], yaw=0.),
        dict(name='chair_far', model='dining_chair_grey', at=[TABLE_AT[0] - .72, TABLE_AT[1], FLOOR + .0002], yaw=90.),
        dict(name='room', model=('storage_hall', dict(x0=-2.6, x1=2.6, y0=-2.4, y1=2.6, h=2.6,
                                                      floor='epoxy', back='plain', left='windows', right='plain')),
             at=[0, 0, 0]),
    ],
    views=[
        dict(eye=(.35, -1.25, .55), target=(.15, .02, -.15), fov=54),
        dict(eye=(1.35, -.75, .48), target=(.15, .02, -.15), fov=52),
    ],
)


def success(r):
    p = r.track('chair')
    d_in = float(p[0, 0] - p[-1, 0])
    dist = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
    hand = np.linalg.norm(r.points('chair') - r.frame('hand')[1], axis=1).min()
    return dict(
        pushed_in=d_in > .22 and dist > .25,
        upright=r.tilt('chair') < 5,
        on_floor=abs(p[-1, 2] - p[0, 2]) < .006,
        still=r.speed('chair') < .02,
        released=hand > .06,
        in_m=d_in,
        dist_m=dist,
        hand_mm=1e3 * hand,
    )
