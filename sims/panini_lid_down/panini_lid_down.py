"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-06-30/Fri_Jun_30_21%3A24%3A29_2023/recordings/MP4/21582473.mp4 | 0–2.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Fold the open lid of a steel panini press shut by the bar at its front. Recording: DROID IPRL+7790ec0a+2023-06-30-21h-24m-29s (11.7 s; a person teleoperates a Franka, CC-BY 4.0).

What happens: the hand closes on the round bar at the front of the open lid at 6 s, swings it over and down through 106 degrees and lets go when the plates lie on each other.
Measured: the lid's axis and the bar's circle (256 mm) from the path of the hand while it holds the bar, 0.7 mm off a circle; the press's outline, the toaster and the counter from both room cameras.
Guessed: the weight of the lid (1.7 kg) and how stiff its hinge is; it stays where it is let go. The real upper plate also rocks on its arms and hangs level when open; here it is fixed to them.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

TOP = .008                                                # the stone
PRESS, PRESS_YAW = (.5735, -.0617), -14.7                 # where the lid's axis crosses the grip's plane
EDGE, YAW = (.456, .098), -22.3                           # a point on the counter's front edge


scene = dict(
    title='Close the lid of the panini press', task='panini_lid_down', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.023, full=True, points=.005))),
    objects=[
        dict(name='press', model='panini_press', at=[*PRESS, TOP+.0002], yaw=PRESS_YAW, joints={'lid': hinge(1.7, .256, 'stiff', angle=106.)}),
        dict(name='toaster', model=('steel_toaster', dict(length=.272, width=.170, height=.198)), at=[.862, -.226, TOP+.0002], yaw=36),
        dict(name='kitchen', model='granite_kitchen', at=[*EDGE, TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    real={'press/lid': 105.}, views=views('panini_lid_down'), start_over='path start',
)


def success(r):
    q = r.angle('press/lid')
    away = np.linalg.norm(r.points('press/lid')-r.frame('hand')[1], axis=1).min()
    return dict(shut=q < 6, was_open=r.angle('press/lid', 0) > 95, still=abs(q-r.angle('press/lid', -min(30, len(r.states)))) < 1.5, let_go=away > .025, shut_deg=q)
