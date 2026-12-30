"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-11/Thu_May_11_15%3A34%3A55_2023/recordings/MP4/23404442.mp4 | 0–3.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a mug by its rim and set it down on the other side of a round table. Recording: DROID IRIS+7dfa2da3+2023-05-11-15h-34m-55s (a person teleoperates a Franka, CC-BY 4.0).

The jaws close on the wall beside the handle and drag the mug 17 mm while they close (8.6 to 9.5 s), lift it 11 cm, carry it over the cloth and a marker and set it down 36 cm further
(14.8 s); the arm rises away. Measured: the mug's rim (radius 60.5 mm, within 1 mm in both room cameras), its foot and handle at the start and at the end, the table's rim, the cloths'
outlines, doily and marker. In the replay it comes to rest 13 mm from where the real one stands. Guesses: the wall's thickness (5 mm; the jaws read 8.9, which is up to 3.5 too wide), the
weight (380 g), how the cloths lie in folds (stiff here; in the recording two ends hang over the rim), the chairs' and the room's shape further off; the glass wall and a small black thing behind the mug are left out.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.112
MUG, GOAL = np.array([.5087, .3460]), np.array([.5612, -.0090])
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0055, full=True, points=.005)))
scene = dict(
    title='Take the white mug beside the blue cloth by its rim and set it down upright on the bare wood next to the white doily', task='mug_beside_doily', exposure=.55, arm=HAND,
    objects=[
        dict(name='mug', model=('xmas_mug', dict(wall=.0050)), at=[*MUG, TOP+.0002], yaw=-161., **loose('glaze', .38)),
        dict(name='marker', model=('board_marker', dict(rgb=(.10, .040, .022), r=.0088, length=.121, tag='brown')), at=[.5056, .1384, -.1034], quat=[.68244, .18187, -.70775, .01721], **loose('plastic', .016)),
        dict(name='table', model=('birch_round_table', dict(r=.457, ground=-.733, turn=20.)), at=[.739, .195, TOP]),
        dict(name='cloths', model='cloths', at=[0, 0, TOP+.0002]),
        dict(name='doily', model='doily', at=[.6900, -.0900, TOP+.0002], yaw=10),
        dict(name='room', model='meeting_room', at=[0, 0, 0]),
        dict(name='stand', model=('casserole_stand', dict(ground=-.845)), at=[0, 0, 0]),
    ],
    then=dict(seconds=.5, move=(0, 0, 0)),
    views=views('mug_beside_doily'),
)


def success(r):
    p, q = r.frame('mug', 0)[1], r.frame('mug')[1]
    return dict(put_down=r.falls('mug') < 1., there=np.hypot(*(q[:2]-GOAL)) < .10, stands=r.tilt('mug') < 4 and abs(q[2]-TOP) < .006, still=r.speed('mug') < .02,
                let_go=np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min() > .02, goal_mm=1e3*np.hypot(*(q[:2]-GOAL)), moved_mm=1e3*np.hypot(*(q-p)[:2]))
