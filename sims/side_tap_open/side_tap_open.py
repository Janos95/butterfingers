"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-08-06/Sun_Aug__6_22%3A50%3A32_2023/recordings/MP4/20103212.mp4 | 0–1.98 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a mixer tap: push the blade at the end of its lying body outwards. Recording: DROID CLVR+236539bc+2023-08-06-22h-50m-32s (8.3 s; a person teleoperates a Franka, CC-BY 4.0).

The blade tips from 14 to about 33 degrees. In the video it is shut at the start; here it stands half open, so that side_tap_shut has the same start and only the text tells.
Measured in both outside pictures (1 to 5 mm off): tap, blade, sink, counter; the end of the way from the blade's tip in the last pictures. One hinge about a slanting axis stands for the two ways the real cartridge turns.
Guesses: how stiff it is (.06 Nm), the walls. Water is not simulated."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

HALF = 14.                                               # degrees the blade stands at when it begins, half open
AT, YAW = [.7477, .0942, .0765], -88.                    # the tap's foot
scene = dict(
    title='Open the tap all the way: push its handle outwards, away from the spout', task='side_tap_open', start_over='path start', real={'sink/lever': 33.-HALF},
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='sink', model='side_tap_sink', at=AT, yaw=YAW, joints=dict(lever=dict(hinge(.12, .06, 'stiff'), angle=HALF))),
        dict(name='stand', model=('robot_stand', dict(ground=-.7695)), at=[0, 0, 0]),
    ],
    views=views('side_tap_open'),
)


def rule(r, lo, hi):
    q = np.degrees(r.states[:, r.index('sink/lever'), 13])
    return dict(turned=lo < q[-1] < hi, still=abs(q[-30:]-q[-1]).max() < 1, hand_away=np.linalg.norm(r.points('sink/lever')-r.frame('hand')[1], axis=1).min() > .03, degrees=q[-1])


def success(r):
    return rule(r, 25, 40)
