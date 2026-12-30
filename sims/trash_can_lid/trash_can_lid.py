"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0016/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=2553.560,2563.640 | 2553.560–2563.640 s | Licence: CC BY 4.0

Close the trash can lid. Recording: hifi4_close_the_trash_can_lid__0016_166, left hand.

A cream rectangular plastic trash can stands on a wood-plank floor in front of a frosted glass wall with horizontal blinds.
Its lid is hinged along the left rim and starts standing open (~101 deg). The left hand reaches in, closes on the free outer
edge of the open lid at ~3.6-3.8 s (jaw gap 22-28 mm), swings the lid ~100 deg clockwise/rightward onto the bin top through
6.0 s, slips onto the top right edge to press it closed (6.4-6.8 s), and lifts straight off by 7.4 s.

Measured: hinge axis and lid arc radius from 52-frame circle fit on the grip path (w96-w148, 0.73 mm rms); open lid corner
triangulated from stationary wrist frames w65-w92 (3.8 mm miss, --tip 322,327); closed rim and grey latch from w162 at
z=-0.96 (raw). Floor is set at z=-0.74 (TABLE_Z=0.555, bin height 0.32 m) so the floor sits below retarget's -0.45 threshold.
Guesses: bin height (0.32 m), interior bag, exact hinge friction/mass (materials.py hinge plain), surrounding room tables.
"""
import numpy as np

from engine.materials import hinge

FLOOR = -.74                                             # floor z; matches storage_hall ground at z=0
HINGE_XY = (-.131, .190)                                 # left hinge line on floor, centered in bin Y

scene = dict(
    title='Close the cream trash can lid', task='hifi4_close_the_trash_can_lid__0016_166', exposure=1.0,
    objects=[
        dict(name='bin', model=('cream_lid_bin', dict(open_deg=103.5, stop_deg=106., skirt=.011, lid_w=.210)), at=[*HINGE_XY, FLOOR + .0002],
             joints={'lid': hinge(mass=.18, width=.210, kind='stiff')}),
        dict(name='room', model=('storage_hall', dict(x0=-2.2, x1=2.4, y0=-2.2, y1=.42, h=2.4,
                                                      floor='planks', back='glass', left='glass', right='plain')), at=[0, 0, 0]),
    ],
    views=[
        dict(eye=(.55, -.95, .25), target=(-.02, .18, -.42), fov=52),
        dict(eye=(-.85, -.85, .20), target=(-.02, .18, -.42), fov=52),
    ],
)


def success(r):
    q = np.array([r.angle('bin/lid', i) for i in range(0, len(r.states), 5)])
    last = r.angle('bin/lid')
    hand = np.linalg.norm(r.points('bin/lid') - r.frame('hand')[1], axis=1).min()
    return dict(
        closed=abs(last) < 4,
        still=abs(last - q[-min(10, len(q)):]).max() < .5,
        released=hand > .08,
        lid_deg=last,
        hand_mm=1e3 * hand,
    )
