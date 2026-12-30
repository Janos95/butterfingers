"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-26/Fri_May_26_10%3A47%3A47_2023/recordings/MP4/23404442.mp4 | 0–1.767 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the chrome kitchen sink faucet spout to the right. Recording: DROID IRIS+7dfa2da3+2023-05-26-10h-47m-47s (a person teleoperates a Franka, CC-BY 4.0).

The swivel faucet spout starts angled ~40 deg left over the stainless-steel sink. The arm approaches with closed jaws (3.2-3.9 s), contacts the left side of the
spout at 4.0 s, pushes it smoothly clockwise ~68 deg rightward over the sink (4.0-6.5 s), and pulls back cleanly (6.6-7.6 s). No water runs. Both room cameras
are fitted to <1 px; faucet base, sink corners, dish rack, and spout start/end triangulated within 0.3-3.6 mm. Countertop is level at z = 0.100 m.
Guesses: spout mass 0.35 kg with stiff hinge from engine.materials so it stays where pushed; background appliances and wall dispensers.
The drawer opens 21.1 cm, then the arm's table is in its way.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, slide

TAP = [.9566, -.3117, .0870]
YAW = -87.56
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=0., full=True, points=.005)))

scene = dict(
    title='Swing the spout of the tap away from the dish rack, over the middle of the sink',
    task='sink_spout_right',
    exposure=.0,
    arm=HAND,
    real={'kitchen/tap': 68.},
    objects=[
        dict(name='kitchen', model=('white_sink_kitchen', dict(rack_box=True)), at=TAP, yaw=YAW,
             joints={
                 'tap': hinge(mass=.35, width=.24, kind='stiff', angle=-40.),
                 'drawer': slide(mass=2.5, kind='runner', q0=0., limits=[0., .211]),
             }),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('sink_spout_right'),
)


def success(r):
    q = r.angle('kitchen/tap')
    dq = q - r.angle('kitchen/tap', 0)
    return dict(
        turned_right=q > -20.,
        not_too_far=q < 65.,
        still=abs(q - r.angle('kitchen/tap', -min(30, len(r.states)))) < 1.5,
        hand_clear=np.linalg.norm(r.points('kitchen/tap') - r.frame('hand')[1], axis=1).min() > .03,
        drawer_shut=abs(r.angle('kitchen/drawer')) < .02,
        turned_deg=dq,
    )
