"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-08-29/Tue_Aug_29_13%3A37%3A33_2023/recordings/MP4/20540549.mp4 | 0–3.233 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Shut the open door of a white cupboard. Recording: DROID REAL+4f8ca688+2023-08-29-13h-37m-33s (a person teleoperates a Franka, CC-BY 4.0).

A white plastic cupboard of three crates stands on a round white table, each crate with two dark ribbed doors. The right door of the middle one stands open, 86 degrees. The hand, its jaws open all the time, comes from
behind the door, swings it round and presses it shut (contact about 6.3 to 11.4 s), then leaves.
Measured in both room cameras (their given fit lies on the arm's outline): twelve corners of the openings, the cupboard's foot and the open door's free edge by crossing rays (0 to 4 mm), from them the place, the turn, the
size, the hinge and the angle; its depth on the table's height; the table as a circle (3 cm), the towel's corners.
Guessed: the door's weight (.25 kg), its hinge (engine/materials.py: a plain one), what is inside and behind. Nothing was tuned.
Not as in the video: the doors are clear dark plastic there, one sees the towels through them; here they are dark and shut the view. The cupboard leans by 1 degree there, here it stands upright.
The Franka's path runs 6 mm higher than tools.retarget made it (fitting it again would overwrite that): the underside of its wider hand pressed on the upper edge of the open door and went in by 1.67 mm; now .6.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, loose

TOP = -.1235

scene = dict(
    title='Shut the open door of the white cupboard', task='cupboard_shut', exposure=1.3, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(full=True))),
    objects=[
        dict(name='cupboard', model='white_cupboard', at=[.8196, .0290, TOP+.0002], yaw=2.3, joints={'door': hinge(.25, .195, angle=85.8)}),
        dict(name='towel', model='folded_towel', at=[.585, .132, TOP+.0003], yaw=-62, **loose('cloth', .09)),
        dict(name='table', model=('gingham_white_table', dict(r=.455, ground=-.7365)), at=[.665, -.06, TOP]),
        dict(name='room', model=('white_corner', dict(x1=2.55, y1=1.55, ground=-.86, boxes=None, desk=None, door=.75)), at=[0, 0, 0]),
        dict(name='stand', model=('gingham_stand', dict(ground=-.86)), at=[0, 0, 0]),
    ],
    views=views('cupboard_shut'), real={'cupboard/door': 85.8},
)


def success(r):
    q = r.angle('cupboard/door')
    return dict(shut=q < 3, still=abs(q-r.angle('cupboard/door', -min(30, len(r.states)))) < 1, turned_deg=r.angle('cupboard/door', 0)-q, left_open_deg=q)
