"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-06/Wed_Dec__6_16%3A23%3A38_2023/recordings/MP4/20252535.mp4 | 0–3.117 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-12-06-16h-23m-38s, CC BY 4.0.
Open jaws push the second drawer below the stone counter. Near corner
(.249,.098,-.060) and end of side (.596,.114,-.095) by stereo. Pull in
camera one at the same height open and closed gives 34 cm. Tray depth,
mass and room extents estimated. Folded mitts travel as one with the drawer.
Camera residual near contact suggested (-5.5, +8.6, +2.1) mm. Shifted the unit
(-5, +1, +2) mm within the stereo error. The left pad brushes the arched pull.
At 9.1 s the open fingers meet the pull. The shorter Franka tips continue
the push 12 mm farther along the slide from 8.8 to 9.6 s, easing back to
the recorded path between 10.65 and 11.35 s.
DOUBTFUL walnut_drawer_shut: start 21/32 with the hand off by 5 mm
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import slide

YAW = 11.5
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z):
    return [.622+c*x-s*y, -.033+s*x+c*y, -.130+z]


scene = dict(
    task='walnut_drawer_shut', title='Close the open dark wood drawer',
    exposure=-.3, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True, points=.005))),
    real={'cabinet/drawer': .344},
    objects=[
        dict(name='cabinet', model='walnut', at=at(0, 0, 0), yaw=YAW,
             joints={'drawer': slide(4.)}),
        dict(name='towel', model='folded_cloth', at=at(.068, .036, .2573), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.780)), at=[0, 0, 0]),
    ], views=views('walnut_drawer_shut'))


def success(r):
    gap = r.angle('cabinet/drawer')
    return dict(closed=abs(gap) < .01, still=abs(gap-r.angle('cabinet/drawer', -min(35, len(r.states)))) < .002,
                gap_mm=1000*gap)
