"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-22/Wed_Nov_22_22%3A42%3A46_2023/recordings/MP4/23804457.mp4 | about 3.817–6.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID WEIRD+d5edb57c+2023-11-22-22h-42m-46s, CC BY 4.0.
The first 16 s of searching are omitted. Open jaws push near the left edge.
Both handle feet triangulated shut at (.492,-.423,-.030) and (.449,-.510,-.031).
The first room camera at those heights gives 215 mm of travel. Same kitchen
as the stove knob recording. Drawer depth, mass, packet shapes and runners estimated.
Panel corner 1@1:971,445 2@65:946,646. The hand brushes the corner on withdrawal.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import slide

YAW = -114.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [.4705+c*(x-.9295)-s*(y-.0925), -.466+s*(x-.9295)+c*(y-.0925), .0705+z]


scene = dict(
    task='packet_drawer_shut', title='Close the top drawer beside the stove',
    exposure=.45, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True, points=.005))),
    real={'kitchen/drawer': .215},
    objects=[
        dict(name='kitchen', model='packet_drawer', at=at(0, 0), yaw=YAW,
             joints={'drawer': slide(3.5)}),
        dict(name='red_bowl', model=('round_bowl', dict(r=.095, height=.075, rgb=(.80, .10, .06), foot=.05, spout=False)), at=at(.38, .47, .0545)),
        dict(name='green_bowl', model='round_bowl', at=at(.09, .52, .0525), yaw=YAW+100),
        dict(name='stand', model=('robot_stand', dict(ground=-.8435)), at=[0, 0, 0]),
    ], views=views('packet_drawer_shut'))


def success(r):
    gap = r.angle('kitchen/drawer')
    return dict(closed=abs(gap) < .009, still=abs(gap-r.angle('kitchen/drawer', -min(40, len(r.states)))) < .002,
                gap_mm=1000*gap)
