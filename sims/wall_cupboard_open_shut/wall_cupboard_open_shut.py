"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-21/Mon_Aug_21_11%3A38%3A09_2023/recordings/MP4/20252535.mp4 | 0–3.683 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Hook a finger behind the bar of a wall cupboard's door, swing it open and push it shut. Recording: DROID TRI+938130c4+2023-08-21-11h-38m-09s (a person teleoperates a Franka, CC-BY 4.0).

The jaws stay open all the time. One finger goes behind the upright bar of the left door from the hinge's side (5.5 s), pulls the door 28 degrees open (9 s), pushes it
back with the same finger and leaves (13 s).

Measured from three recordings of the same morning together (11h-38m, 11h-39m, 11h-50m; `droid fix` calls camera 20252535 FINE in all three, 25947356 WRONG or DOUBTFUL, so
its pose was fitted again): the finger tips, both sockets, the counter's edge, the doors' corners and bars in both room cameras and in the wrist camera, whose place on the
hand was fitted too: mostly 1 to 4 px, single points up to 16. That fit alone put the bar 1 cm into the finger, in all three recordings. So the last condition is
that the finger fits between bar and door: it moved the cupboard by 9 mm. The door's angle comes from its free corner in both cameras (27.7).
Weak: the real finger bends a little at the widest point (seen in the wrist picture), ours does not: there the hand lags up to 10 mm behind the recording, against 60 N.
Guessed: the door's 6 kg, a plain hinge without a spring (in 11h-39m the door stands still while the hand moves on), the cupboard's height (1.42 m above the counter) and its shelf.
Not as in the video: the open black shelf with mugs beside the cupboard is only its lower board; white cable for the orange one; no spatula; cups without print; the arm
stands on another place, so the bench is empty.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

TOP = -.006

scene = dict(
    title='Swing the left door of the wall cupboard open by its handle, then push it shut again', task='wall_cupboard_open_shut', arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='kitchen', model=('kitchenette', dict(door='upper')), at=[.233, .138, TOP], yaw=-.34, joints={'door': hinge(6., .59)}),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.905)), at=[0, 0, 0]),
    ],
    views=views('wall_cupboard_open_shut'), real={'kitchen/door': 27.6}, start_over='path', exposure=1.4,
)


def success(r):
    q = np.degrees(r.states[:, r.index('kitchen/door'), 13])
    return dict(opened=q.max() > 18, shut=abs(q[-1]) < 1, still=abs(q[-30:]-q[-1]).max() < .3, hand_clear=np.linalg.norm(r.points('kitchen/door')-r.frame('hand')[1], axis=1).min() > .04, widest_deg=q.max(), door_deg=q[-1])
