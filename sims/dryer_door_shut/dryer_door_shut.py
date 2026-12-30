"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-07/Thu_Dec__7_17%3A26%3A20_2023/recordings/MP4/28451778.mp4 | 0–2.47 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the open door of a white dryer shut. Recording: DROID TRI+52ca9b6a+2023-12-07-17h-26m-20s (10.4 s; a person teleoperates a Franka, CC-BY 4.0).

0.0  a garage laundry: a white dryer, its big side-hinged door 120 degrees open; the open hand hangs in front of it
4.9  the hand comes down behind the door, pushes its outer face with the fingers for .8 s and draws back; the door rolls on by itself to 51 degrees and stops there (7.3 s)
7.7  a second push, the door runs ahead of the hand and falls shut at 9.9 s; the hand moves away
Measured: hinge, size and angles of the door from 44 clicks on its corners in both room cameras at five moments (most within 5 px, 3 mm where the two cameras cross): 565 mm wide, hinge upright within .3 degrees, 120 degrees open at the start, shut at the end.
Sink, bucket, heaters, box by clicks in both cameras, the stool in one; the shelves and all behind the arm by eye. No catch in the sim; the real door has a hook that clicks.
Chosen by the video: the door's weight, 8 kg: with the usual furniture hinge it then rolls on as far after the first push as the real one. (With 5 kg it stops at 73 degrees and the second push meets
its upper edge; with 5, 6.5, 7.5 and 9 kg the sim passes too.) The catch, the drum and what lies in it are drawn only."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import hinge

AT, YAW = [.7222, .3241, -.029], -21.7                    # the hinge at the door's top front corner; the way the dryer faces


scene = dict(
    title='Push the open white dryer door shut', task='dryer_door_shut', exposure=1.5,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='dryer', model='neptune_dryer', at=AT, yaw=YAW, joints={'door': hinge(8.0, .565)}),
        dict(name='room', model='laundry_corner', at=AT, yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.89)), at=[0, 0, 0], quat=mat_quat(base('dryer_door_shut')[0]).tolist()),
    ],
    real={'dryer/door': 120},                              # degrees, from the door's corners in both room cameras
    views=views('dryer_door_shut'),
)


def success(r):
    q = r.angle('dryer/door')
    return dict(shut=q < 3, still=abs(q-r.angle('dryer/door', -30)) < .3, hand_off=np.linalg.norm(r.points('dryer/door')-r.frame('hand')[1], axis=1).min() > .05)
