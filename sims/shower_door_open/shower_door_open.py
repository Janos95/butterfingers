"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-07-19/Wed_Jul_19_13%3A06%3A25_2023/recordings/MP4/23897859.mp4 | 0–2.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A glass shower door is pulled open by its handle. DROID ILIAD+5e938e3b+2023-07-19-13h-06m-25s, 12.6 s (CC-BY 4.0).

The jaws close on the outer bar of the steel handle at 6.8 s (22 mm), swing the door towards the arm from 7.2 to 10.3 s and let go; in the video its free edge moves 24 cm, 18 to 20 degrees.
Edge, handle, fixed pane, wall and towel bar were clicked in both room cameras before and after; pane and closed door stand in one plane at 58 to 60 degrees. The hinge is not in any picture:
it is where the hand's arc, that plane and the hand's own turning (21.6 degrees) agree best, 77 cm from the edge (the arc alone would allow 65 to 95 cm).
There is no glass here: door and pane are pale and solid, so the shelf with bottles behind them is left out. Guessed: the door's weight (28 kg, 8 mm glass), the wall at its hinge, the shower's
back walls, the room behind the arm.
Weak: the path of 13h-06m-46s, which pulls the same door by the handle's upper bend, closes beside it here: the handle is about 1 cm off up there.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path shower_door_open; tools.retarget would overwrite it). Copied, the door stays short of the 12 degrees
(0 of 16 with an earlier engine, in which the hand lets go more gently). It takes the same bar of the handle, the fingers 60 degrees from straight down, leads the door 18 degrees round and lets go.
OUT FOR THE FRANKA: from the one place found the arm's foot stands on the back of the office chair. On the floor there is none: 108 places tried, everywhere the elbow meets the door as it opens.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

HANDLE = .678, .0457, .234                                  # seen from the hinge

scene = dict(
    title='Pull the glass shower door open by its steel handle', task='shower_door_open', exposure=.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.022, full=True, points=.005))),
    objects=[
        dict(name='shower', model='white_shower', at=[.292, -1.090, 0], yaw=59.5, joints={'door': hinge(28., .768)}),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('shower_door_open'), start_over='path',
)


def success(r):
    q, before = r.angle('shower/door'), r.angle('shower/door', -min(20, len(r.states)))
    bar = r.frame('shower/door')[0] @ HANDLE+r.frame('shower/door')[1]                      # the middle of its outer bar
    return dict(open=q > 12, released=np.linalg.norm((r.frame('hand')[1]-bar)[:2]) > .04, still=abs(q-before) < .5, opened_deg=q)
