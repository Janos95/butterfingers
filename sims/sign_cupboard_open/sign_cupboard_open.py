"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-15/Mon_May_15_15%3A58%3A36_2023/recordings/MP4/23404442.mp4 | 0–3.8 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a wall cupboard by its bar. Recording: DROID IRIS+7dfa2da3+2023-05-15-15h-58m-36s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. One finger goes behind the steel bar of the door with the green and yellow sheet of paper (8 to 9 s), draws the door open (to 13 s) and leaves it at 63 degrees, 62 to 64 in the
video; then the hand goes away.
Measured: the kitchen's place, the door's size (392 mm), hinge, bar and last angle from 21 clicks in both room cameras in one fit (3 px on average, at worst 8). Both cameras lie on their side in this recording.
The bar of the door beside it stands out less (22 mm against 30.5; each measured alone in both cameras), else the finger does not get in.
Tuned: the hinge's axis, 5 mm in front of the door and 10 mm beside its edge (hidden hinges do not turn about the edge); the clicks leave it open by 12 mm and more. With the axis at the corner the finger slips off the bar at 54 degrees.
The Franka's path is ours: on the recorded one its finger does not get in between the two bars. It takes the bar between its jaws, turns along with the door and lets go.
Guesses: the door's height (985 mm, its top is out of the pictures) and weight (5 kg, from its size in board) and with it the friction in its hinges, what is in the cupboard. Everything but the door is fixed.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Open the wall cupboard door with the green and yellow sheet of paper on it at least 45 degrees', task='sign_cupboard_open', start_over='path', real={'kitchen/door': 63}, arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='sign_kitchen', at=[.9508, .1066, .4623], yaw=-36.17, joints={'door': hinge(5.0, .392)}),
        dict(name='stand', model=('candy_stand', dict(ground=-.8215)), at=[0, 0, 0]),
    ],
    views=views('sign_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 45, still=abs(q-r.angle('kitchen/door', -30)) < 1., hand_clear=np.linalg.norm(r.points('kitchen/door')-r.frame('hand')[1], axis=1).min() > .05, open_deg=q)
