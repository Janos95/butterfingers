"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-13/Wed_Dec_13_14%3A22%3A03_2023/recordings/MP4/28451778.mp4 | 0–2.467 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-12-13-14h-22m-03s, CC BY 4.0.

Closed fingers push the paddle at 6.5-7.5 s. The two cameras give spindle and tip
(1@5:620,466 2@5:680,529 and 592,464 675,511), tank cap and tissue box.
About 14 mm descent at 37 mm radius. Spring preload and stop beyond the observed
stroke estimated. Bowl profile and tile extents approximate, basin and screen omitted.
The Franka presses 3 mm deeper at 6.90-7.45 s, ramped from 6.30 and back by 7.85,
to match the 23 degree stroke with shorter pads. Original retarget reached 18 degrees.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Press the toilet flush lever down', task='cistern_flush',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.001, full=True, points=.005))),
    real={'toilet/lever': 21.},
    objects=[
        dict(name='toilet', model='cistern', at=[.635, -.493, -.071], yaw=7.3,
             joints={'lever': hinge(.058, .057, stiffness=.52, rest=-.15, damping=.012)}),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ], views=views('cistern_flush'))


def success(r):
    angle = float(np.degrees(r.states[:, r.index('toilet/lever'), 13].max()))
    return dict(pressed=angle >= 17., peak_deg=angle)
