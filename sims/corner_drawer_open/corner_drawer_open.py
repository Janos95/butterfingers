"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-14/Tue_Nov_14_10%3A43%3A43_2023/recordings/MP4/20252535.mp4 | 0–4.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the drawer in the corner of a kitchen: first by its bow, then from inside. Recording: DROID TRI+52ca9b6a+2023-11-14-10h-43m-43s (a person teleoperates a Franka, CC-BY 4.0).

The counter of corner_drawer_shut, two minutes later: the drawer beside the inner corner is shut, the one beside it stands open. The hand comes slanting from the front, one finger goes behind the bow and pulls
the drawer out by 12 cm (7.8 to 9 s). Then the hand rises, shuts its jaws, reaches into the drawer from above and pushes its front from inside out to 27 cm (13.5 to 15.3 s).
Measured: the room as in corner_drawer_shut (cameras and arm have not moved, the counter's corner is on the same pixel); how far the drawer stands out after the first pull (11 to 12.5 cm) and at the end (26 to 28 cm)
and the other one (27 cm) on the height of the fronts' upper edge in both room cameras.
Guessed: the drawer's weight (3 kg) and its friction (engine/materials.py: metal runners, since in the video it stops where the hand leaves it, both times). Nothing was tuned.
Here the drawer comes out by 10.4 cm at the first pull and ends at 24.7 cm with DROID's hand, 28.2 cm with the Franka's (the video: 11 to 12.5 and 26 to 28 cm): a fingertip rubs along the upper edge of its front.
Weak: with open jaws, or the hand a little aside, it passes too; from outside the hand is hard to see (.58 of it).
Not as in the video: no bag on the turntable, no paper lying on the counter, the far part of the kitchen is missing.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import slide

LEAN, YAW = base('corner_drawer_open')[0], -38.24  # measured in the arm's frame -> level world
corner = LEAN @ [.8708, -.0174, .1064]                   # the counter's inner corner; the model begins 1.164 m from it
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))

scene = dict(
    title='Open the closed drawer in the corner under the counter at least 20 cm', task='corner_drawer_open', exposure=.9, arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='kitchen', model=('cup_kitchen', dict(beside=.272)), at=[corner[0]+1.164*s, corner[1]-1.164*c, corner[2]], yaw=YAW, joints={'drawer': slide(3.)}),
        dict(name='stand', model=('robot_stand', dict(ground=-.799)), at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('corner_drawer_open'), real={'kitchen/drawer': .27},
)


def success(r):
    q = r.angle('kitchen/drawer')
    return dict(open=q > .20, still=abs(q-r.angle('kitchen/drawer', -min(30, len(r.states)))) < .002, hand_clear=np.linalg.norm(r.points('kitchen/drawer')-r.frame('hand')[1], axis=1).min() > .05, pulled_mm=1e3*q)
