"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-11-24/Fri_Nov_24_22%3A17%3A56_2023/recordings/MP4/27432424.mp4 | 0–4.73 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Shut the right one of the pair of cupboard doors above the cooker hood. Recording: DROID IPRL+89b42cd2+2023-11-24-22h-17m-56s (20.2 s; a person teleoperates a Franka, CC-BY 4.0).

The door stands 94 degrees open; the first wrist picture does not show it. The hand shuts, goes round the door and pushes it from outside (10.5 to 12.3 s). From about 45 degrees on the real door runs on by itself and creeps shut:
its hinges brake softly, which the engine cannot. So the recording is cut at 11.9 s and the hand pushes on, 34 cm to the wall (`then`): this end is ours, and at the end the hand stays at the door.
Measured in both outside pictures (4.7 pixels off in the middle): doors, bars, hood, stove, counter. The recorded wrist picture stands on its head compared with ours.
Guesses: the doors' weight (4.5 kg) and friction, what is in the cupboard, everything outside the pictures. The fryer is a plain box; pan and spoon on the stove are left out."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

AT, YAW = [.7339, -.0038, .4091], -89.48                 # the lower edge of the gap between the doors; x runs to the right along them
SIZE = (4.5, .383)                                       # kg, m from the hinges to the free edge
OPEN = 94.                                               # degrees the open door stands at
PUSH = (.309, .133, 0)                                   # m to the wall, the way the hand goes on when the recording is cut


def things(left=0., right=0.):
    """left, right: how far the two doors are open."""
    return [dict(name='kitchen', model='hood_kitchen', at=AT, yaw=YAW, joints=dict(door_left=dict(hinge(*SIZE), angle=left), door_right=dict(hinge(*SIZE), angle=right))),
            dict(name='stand', model=('robot_stand', dict(ground=-1.2750)), at=[0, 0, 0])]


scene = dict(
    title='Shut the right cupboard door above the cooker hood, the one that stands open', task='hood_cupboard_right_shut', start_over='path first', real={'kitchen/door_right': -OPEN}, then=dict(seconds=2.2, move=PUSH),
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))), objects=things(right=OPEN), views=views('hood_cupboard_right_shut'),
)


def rule(r, which, lo, hi, away=True):
    """That door ends between lo and hi degrees and stays there, the other one stays as it was."""
    other = dict(door_left='door_right', door_right='door_left')[which]
    q, o = (np.degrees(r.states[:, r.index(f'kitchen/{n}'), 13]) for n in (which, other))
    out = dict(moved=lo < q[-1] < hi, still=abs(q[-30:]-q[-1]).max() < 1, other_stays=abs(o-o[0]).max() < 8, degrees=q[-1])
    return dict(out, hand_away=np.linalg.norm(r.points(f'kitchen/{which}')-r.frame('hand')[1], axis=1).min() > .05) if away else out


def success(r):
    return rule(r, 'door_right', -1, 4, away=False)
