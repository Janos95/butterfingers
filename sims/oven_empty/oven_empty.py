"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0091/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10909.440,10932.000 | 10909.440–10932.000 s | Licence: CC BY 4.0

Take the baking tray and the rack out of a table oven. Recording: hifi3_take_out_the_baking_tray_and_the_oven_rack.

The jaws take the tray by its front edge (3.8 s), draw it out (5.5 s), lay it on the table to the right (8.6 s), then do the same with the rack (13 s, 19.9 s), which comes to lie on the tray.
Place and height of both front edges come from lines followed through several frames of the glove camera; the oven from its knobs and its opening, the table's
right front corner and the tray's depth from its outline lying there. It lies flat beside
the open door, so it is at most 31 cm wide.
Guesses: the rack's depth, how far the ledges stand out, the thickness of the tray's rim (it has to fill the jaws), their masses, and the oven's depth. The red pot holder beside the oven is about a quarter of the tray width in the head view. Its thickness and mass are estimates.
Our Franka stands on a pedestal to the left of the table. Its palm would strike the open door with a level grip, so it approaches the tray rim from 43 degrees above horizontal, and the rack rod from 15 degrees.
The unchanged glove recording has 3.95 mm of jaw penetration at the rim. It is not the Franka demonstration."""
import numpy as np
from engine.materials import loose

YAW, FRONT = 3.9, np.array([-.105, .3554])               # of the oven; the middle of its front
a = np.radians(YAW)
turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
spot = lambda x, y, z: [*(FRONT+turn @ [x, y]).tolist(), z]

scene = dict(
    start_over="path first",
    title='Take the tray and the rack out of the oven and lay both flat on the table to its right, then move the hand clear', task='hifi3_take_out_the_baking_tray_and_the_oven_rack', exposure=.85,
    objects=[
        dict(name='tray', model='baking_tray', at=spot(.007, .003, .0809), yaw=YAW, mass=.25, friction=.5),
        dict(name='rack', model='oven_rack', at=spot(0, .021, .1434), yaw=YAW, mass=.16, friction=.5),
        dict(name='oven', model=('wide_oven', dict(ledges=(.0806, .1431), broad=.020)), at=spot(0, 0, 0), yaw=YAW, joints={'door': dict(mass=.75, damping=.12, friction=.12, mu=.4, angle=92.)}),
        dict(name="pot_holder", model=("block", dict(size=(.076, .076, .007), r=.003, rgb=(.51, .055, .035))), at=spot(.345, .143, .0002), yaw=YAW-8, **loose("rubber", .040)),
        dict(name='table', model=('white_desk', dict(size=(.92, .66))), at=spot(-.005, .007, 0), yaw=YAW),
        dict(name='fan', model='stand_fan', at=spot(.65, .55, -.742), yaw=-20),
        dict(name='room', model=('loft', dict(x0=-1.6, x1=2.6, y0=-2.6, y1=.75, floor='planks', back='white', left='white')), at=spot(0, 0, -.742), yaw=YAW),
    ],
    views=[dict(eye=(.62, -.45, .52), target=(.08, .20, .07), fov=54), dict(eye=(-.50, -.42, .46), target=(.05, .20, .07), fov=56)],
)


def success(r):
    tray, rack = r.points('tray'), r.points('rack')
    side = lambda p: float(((p[:, :2]-FRONT) @ turn)[:, 0].mean())
    return dict(hand_clear=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('tray', 'rack')) > .05,
                both_right_of_the_oven=side(tray) > .25 and side(rack) > .25, tray_on_the_table=abs(tray[:, 2].min()) < .005 and tray[:, 2].max() < .03, rack_laid_down=rack[:, 2].min() > -.005 and rack[:, 2].max() < .05,
                still=r.speed('tray') < .03 and r.speed('rack') < .03, released=min(r.distance('hand', 'tray'), r.distance('hand', 'rack')) > .10,
                tray_mm=1e3*side(tray), rack_mm=1e3*side(rack), rack_top_mm=1e3*rack[:, 2].max())
