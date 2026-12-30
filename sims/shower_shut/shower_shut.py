"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-10-11/Wed_Oct_11_22%3A47%3A56_2023/recordings/MP4/27432424.mp4 | 0–2.583 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push a shower's glass door shut. Recording: DROID IPRL+5085c3ce+2023-10-11-22h-47m-56s (a person teleoperates a Franka, CC-BY 4.0).

The arm stands in a small white bathroom; the glass door of the shower stands 25 degrees open towards it. The hand comes down beside the door's handle, jaws open the whole time, leans the tip of one finger against the glass
half way between hinge and handle (5.7 s), pushes the door shut (7.7 s) and draws back (8.4 to 11 s).
Measured in the two room cameras before and after: both ends of the handle, its bar and the door's free edge, fitted together as one leaf on one hinge (most points within 3 px), with the leaf's angle in 7 pictures of the push, in which the
finger must lie on the glass: hinge within about 2 cm, 25 to 27 degrees of swing, handle 60 cm from the hinge, 21.5 cm long. The floor from the door's lower corner in the wrist camera.
Guessed: the door's weight (glass, 28 kg), the friction of its hinge, the shower's depth, the armchair's size, the room behind the arm. Nothing was tuned.
Not as in the video: the renderer has no glass, so door and pane are pale and solid; tap and bottle shelf behind them are left out.
The real hinge pulls the door shut by itself over the last 15 degrees or so (seen in 23h-18m-22s: the hand stands still and the door closes within a second); ours has plain friction, so here the hand has to push all the
way, as it does in this recording. That is why the two other recordings, laid over the same shower by its handle, leave our door ajar: 23h-08m-58s at 5 degrees, 23h-18m-22s at 17, where the real one fell shut.
The outside camera was placed by hand, in the room beside the arm (eye -.2956 .7786 1.109, target .576 -.186 .209): tools.view puts it into the shower, where the door hides the hand. After a new `tools.retarget` it has to be put back.
The door opens 67 degrees, then the arm's stand is in its way.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge

HINGE, YAW, OPEN, FLOOR = (.4434, -.5628), 54.0, 25.4, -.97
u = np.radians(YAW)


def at(x, y, z=0.):
    """x along the closed glass from the hinge, y from it into the room."""
    return [HINGE[0]+np.cos(u)*x-np.sin(u)*y, HINGE[1]+np.sin(u)*x+np.cos(u)*y, z]


scene = dict(
    title='Push the glass shower door shut', task='shower_shut', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(full=True, points=.005))), real={'shower/door': OPEN}, start_over='path start',
    objects=[
        dict(name='shower', model='flask_shower', at=at(0, 0), yaw=YAW, joints={'door': {**hinge(28., .684, limits=[0., 1.168]), 'angle': OPEN}}),
        dict(name='chair', model='leather_chair', at=at(1.075, .445, FLOOR), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(x0=-.40, ground=FLOOR)), at=[0, 0, 0]),
    ],
    views=views('shower_shut'),
)


def success(r):
    q = r.angle('shower/door')
    return dict(shut=q < 2., still=abs(q-r.angle('shower/door', -50)) < .5, hand_clear=r.local(r.frame('hand')[1], 'shower')[1] > .10, door_deg=q)
