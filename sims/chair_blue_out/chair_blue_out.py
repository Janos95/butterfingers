"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0015/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17818.080,17829.760 | 17818.080–17829.760 s | Licence: CC BY 4.0

Pull the dark blue dining chair out from the checked-cloth table. Recording: hifi4_pull_the_dining_chair_out_from_the_dining_table__0015_1246, right hand.

A dark blue upholstered dining chair with a narrow rim sits tucked under the front side of a dining table covered with a
pink-and-white checked tablecloth on a dark green epoxy floor, beside a golden wire chair on the right and two blue chairs
across the table. The right hand reaches onto the top backrest rim at 5.2-5.6 s (jaw gap 14.7-15.1 mm), pulls the chair
~53 cm straight backward (-y/-x) through 8.4 s, opens cleanly at 8.6 s, and retracts.

Measured: backrest grip position, constant yaw (+81 deg) and flat z (-0.759 +/- 0.003 m) from w136-w211 (--tip 316,326);
narrow 16 mm rim width from recorded 14.7-15.1 mm jaw gap. Floor set at z=-0.74 (TABLE_Z=0.805) below retarget's -0.45 threshold.
Guesses: chair mass (5.0 kg, MU['metal'] for smooth leg glides on epoxy floor), table size/drape and surrounding chairs/room.
"""
import numpy as np

from engine.materials import GLIDE, loose

FLOOR = -.74
CHAIR_AT = (.226, .463)                                  # backrest top-center on floor at start
YAW = 171.                                               # chair faces +81 deg (into checked table)
TABLE_AT = (.40, 1.24)                                   # pink-checked table ahead of chair

scene = dict(
    title='Pull the front blue dining chair at least 38 cm out from the pink checked table',
    task='hifi4_pull_the_dining_chair_out_from_the_dining_table__0015_1246',
    exposure=1.0,
    objects=[
        dict(name='chair', model=('dining_chair_grey', dict(rim=.0058, rgb=(.11, .16, .30))),
             at=[*CHAIR_AT, FLOOR + .0002], yaw=YAW, **loose('cloth', 5.0, glide=GLIDE)),
        dict(name='table', model=('rose_check_table', dict(half=.52, drop=.14, pitch=.09)),
             at=[*TABLE_AT, .003], yaw=-9.),
        dict(name='wire_chair', model=('hoop_chair', dict(tube=.0080)),
             at=[CHAIR_AT[0] + .76, CHAIR_AT[1] - .06, FLOOR + .0002], yaw=-10.),
        dict(name='blue_far_l', model=('dining_chair_grey', dict(rim=.0080, rgb=(.11, .16, .30))),
             at=[TABLE_AT[0] - .24, TABLE_AT[1] + .98, FLOOR + .0002], yaw=-9.),
        dict(name='blue_far_r', model=('dining_chair_grey', dict(rim=.0080, rgb=(.11, .16, .30))),
             at=[TABLE_AT[0] + .38, TABLE_AT[1] + .94, FLOOR + .0002], yaw=-9.),
        dict(name='room', model=('storage_hall', dict(x0=-2.6, x1=2.6, y0=-2.4, y1=2.8, h=2.6,
                                                      floor='epoxy', back='plain', left='windows', right='plain')),
             at=[0, 0, 0]),
    ],
    views=[
        dict(eye=(-.65, -.75, .55), target=(.22, .35, -.15), fov=54),
        dict(eye=(1.15, -.65, .50), target=(.22, .35, -.15), fov=52),
    ],
)


def success(r):
    p = r.track('chair')
    d_out = float(p[0, 1] - p[-1, 1])
    dist = float(np.linalg.norm(p[-1, :2] - p[0, :2]))
    hand = np.linalg.norm(r.points('chair') - r.frame('hand')[1], axis=1).min()
    return dict(
        pulled_out=d_out > .35 and dist > .38,
        upright=r.tilt('chair') < 5,
        on_floor=abs(p[-1, 2] - p[0, 2]) < .006,
        still=r.speed('chair') < .02,
        released=hand > .06,
        out_m=d_out,
        dist_m=dist,
        hand_mm=1e3 * hand,
    )
