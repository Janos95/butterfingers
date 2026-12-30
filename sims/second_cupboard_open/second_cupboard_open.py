"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-01/Thu_Jun__1_15%3A21%3A45_2023/recordings/MP4/23404442.mp4 | 0–3.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a cupboard door by its handle.
Recording: DROID IRIS+7dfa2da3+2023-06-01-15h-21m-45s (a person teleoperates a Franka, CC-BY 4.0; its text calls it a drawer, but it is a door).
The second door from the left hangs on its right side and has a short square bar across its lower left as a handle.
The jaws shut on the bar (9.3 to 10.7 s, 11 mm), swing the door open in an arc and let go; it stays where it is.
The door to its left stands wide open all the time (wood_cupboard_close shuts that one, seen from another place).
Measured: door corners and handle clicked in both room cameras and the wrist camera, fitted together with the arc of the hand, which gives the place of the hinge; door 298 x 715 mm.
At the end of the video the door stands 61 degrees open; in the sim 49 with the recorded hand, because the stiff pads leave the bar a little earlier, and 62 with the Franka.
Changed: the cupboards stand 5 mm further in than measured, because the recorded finger tips end in front of the door.
Guesses: the door's weight (2.6 kg) and its friction (a plain cupboard hinge, engine/materials.py), all that lies behind the doors; counter and kitchen machines are placed only roughly.
The outside camera shows half of the door at the start, the hand and its counter being in front; at the end all of it.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path second_cupboard_open; tools.retarget would overwrite it).
It takes the same bar from above, leaned 30 degrees towards the hinge, the jaws turned askew by 45, swings the door 61 degrees round, turning with it, and lets go.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, base, views
from engine.materials import hinge

LEAN = base('second_cupboard_open')[0]
FRONT, YAW = np.array([.6611, .6585, -.0045]), -99.98
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place seen from the cupboards: x along them to the right, y into them, z above the upper edge of the doors."""
    return [float(v) for v in FRONT+[c*x-s*y, s*x+c*y, z]]


scene = dict(
    title='Open the second wooden cupboard door from the left at least 45 degrees', task='second_cupboard_open', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.011, full=True, points=.005))), real={'kitchen/door': 61.},
    objects=[
        dict(name='kitchen', model='cupboards', at=at(0, .005), yaw=YAW, joints={'door': hinge(mass=2.6, width=.297, kind='plain')}),
        dict(name='stand', model='lab_stand', at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('second_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 45., still=abs(q-r.angle('kitchen/door', -min(30, len(r.states)))) < 1.5, was_shut=r.angle('kitchen/door', 0) < 5., open_deg=q)
