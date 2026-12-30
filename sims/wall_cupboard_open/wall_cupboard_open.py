"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-10-16/Mon_Oct_16_22%3A07%3A54_2023/recordings/MP4/27432424.mp4 | about 1.017–3.967 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the narrow wall cupboard beside the range hood. Recording: DROID IPRL+5085c3ce+2023-10-16-22h-07m-54s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles, the jaws stay open. A finger behind the bar handle pulls the door ajar (7 to 8 s), then the hand reaches round its edge and pushes it from inside to 62 degrees, and at
15 to 16.5 s to 94. In the video the door goes to 72 and 94 degrees (its lower corner in room camera 1); there it swings back by itself to 84 while the hand leaves, here it stays: we have no hinge that does so.
Kitchen: corners of doors, hood and counter in both room cameras, 2 to 5 mm; the cameras are those fitted on the recording of 22h-08m-42s, one minute later. The door hangs on cup hinges (seen in the video).
Guesses: the door's weight (3.4 kg, chipboard of its size), what is in the cupboard, the room behind the arm.
start_over='path': 20 cm above the door's top the hand would begin over the ceiling. The Franka's path is cut to 4.3 .. 16.9 s, the whole one finds no place for an arm. Its post
stands in the sink: elsewhere no arm reaches the door, and the tool takes the sink's floor for the room's.
`ready --physics`: DOUBTFUL, 27 of 32 with the hand off by 5 mm.
The Franka's path is ours, not the recorded one, which only hooked: it closes on the handle of the door (fitting the path again would overwrite it).
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge

HINGE, YAW = [.7026, -.1276, .2652], -3.18                    # the door's lower front corner on its hinge side; the kitchen's x runs into the wall

scene = dict(
    title='Open the narrow cupboard door next to the range hood at least 60 degrees', task='wall_cupboard_open', exposure=1.7, start_over='path',
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(full=True))),
    objects=[
        dict(name='kitchen', model='maple_kitchen', at=HINGE, yaw=YAW, joints={'door': hinge(3.4, .25)}),
        dict(name='stand', model=('robot_stand', dict(ground=-1.165)), at=[0, 0, 0]),
    ],
    views=views('wall_cupboard_open'), real={'kitchen/door': 93.7},
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 60, still=abs(q-r.angle('kitchen/door', -30)) < 1.,
                hand_clear=np.linalg.norm(r.points('kitchen/door')-r.frame('hand')[1], axis=1).min() > .05, door_deg=q)
