"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-04-12/Wed_Apr_12_16%3A55%3A37_2023/recordings/MP4/20521388.mp4 | 0–2.67 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the marker out of the steel pot and lay it on the table. Recording: DROID RAIL+80edfcb1+2023-04-12-16h-55m-37s (11.3 s).

The marker leans in the pot, its cap stands out over the rim. 5.2 s: the jaws close on the cap; it is lifted 10 cm, carried 14 cm to the right and laid flat on the table at 8.9 s; the hand opens and leaves.
Measured in both room pictures: the pot's rim (radius 47 mm) and foot as circles (1 to 2 px); the table's height by the foot and by a crumb on it (they differ by 2 mm);
the marker's axis in the pot and on the table at the end (117 mm long, its axis 9 mm over the table; both lines agree with the pot's inside to 1 mm). The jaws read 18 mm on the cap, which is 17.6 mm thick.
Guesses: the weights (pot 160 g, marker 17 g), friction by material; the room behind is only roughly alike."""
from math import cos, radians, sin

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DESK = -.0272


def lying(yaw, pitch):
    """x y z w: turned by yaw about z, its +x end raised by pitch (degrees)."""
    a, b = radians(yaw)/2, -radians(pitch)/2
    return [-sin(a)*sin(b), cos(a)*sin(b), sin(a)*cos(b), cos(a)*cos(b)]


scene = dict(
    title='Take the marker out of the steel pot and lay it on the table', task='marker_from_pot', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.018, full=True))),
    objects=[
        dict(name='desk', model=('cherry_desk', dict(size=(.36, .64), card=.20, plank=(.02, .27, .150))), at=[.3680, -.2950, DESK], yaw=4),
        dict(name='pot', model='tall_pot', at=[.4886, .0108, DESK+.0002], yaw=-50, **loose('metal', .16)),
        dict(name='marker', model='expo_marker', at=[.4958, .0043, .0191], quat=lying(-17.4, 39), **loose('plastic', .017)),
        dict(name='stand', model=('rail_stand', dict(edge=.340, clamps=(-.110, .135))), at=[0, 0, 0], yaw=4),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    real={'marker': .097},
    views=views('marker_from_pot'),
)


def success(r):
    q, p, first = r.points('marker'), r.frame('pot')[1], r.points('marker', i=0)
    return dict(on_table=DESK-.003 < q[:, 2].min() and q[:, 2].max() < DESK+.026, beside_pot=np.linalg.norm(q[:, :2]-p[:2], axis=1).min() > .055, was_in_pot=np.linalg.norm(first[:, :2]-r.frame('pot', 0)[1][:2], axis=1).min() < .040 and first[:, 2].min() < DESK+.03,
                pot_stands=r.tilt('pot') < 30 and np.linalg.norm(p-r.frame('pot', 0)[1]) < .06, released=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('marker') < 1.3, still=r.speed('marker') < .03)
