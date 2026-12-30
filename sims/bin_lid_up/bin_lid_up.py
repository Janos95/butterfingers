"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-09-22/Fri_Sep_22_19%3A52%3A33_2023/recordings/MP4/27432424.mp4 | 0–2.07 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the button on the rim of the white bin so that its lid springs open. Recording: DROID IPRL+w026bb9b+2023-09-22-19h-52m-33s (a person teleoperates a Franka, CC-BY 4.0), 9 s.

The open hand comes over the bin (4 s), one finger tip presses the button at the end of the rim (6.9 to 7.3 s) and the hand goes up; the lid follows it and stands open from 7.6 s on.
The way back of kitchen_bin_lid_shut: same kitchen, twenty minutes earlier, but the arm stands at its other end, before the corner beside the sink
(corner and both counters by clicks, 5 cm and 4 degrees; the wine cooler and drawers only roughly in place, no fridge). Measured: outline of the rim, the band and the lid's groove by both room cameras
(5 to 15 mm, at rest and after the press; the video's bin is pushed 1 cm aside by the press, here it is fixed), the button's corners (3 to 8 mm), the lid's hinge line a quarter of the way in,
seen with the lid open; it opens in .7 s to about 103 degrees. The height of the rim is good to 5 mm; it is set so that the recorded finger presses the button in by its 5 mm.
Guesses: way of the button (5 mm, it lets the lid go at 3.5), springs, damping, the lid's weight. The button is 25 mm wide, not 36, and does not touch the lid. An empty hard bag is in the bin.
"""
import numpy as np

from models.scenes.robot_views import arm, base, views
from engine.materials import catch

R, _ = base('bin_lid_up')
place = lambda p: [float(x) for x in R @ p]

scene = dict(
    title='Press the button on the rim of the white bin to open its lid', task='bin_lid_up', exposure=0.,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))), real={'bin/lid': 103},
    objects=[
        dict(name='bin', model='push_bin', at=place([.7591, -.1519, -.1870]), yaw=63.4, joints={
            'button': dict(mass=.010, friction=.2, damping=2., mu=.3),
            'lid': {**dict(mass=.35, friction=.01, damping=.12, mu=.5), **catch(12., .25, key='bin/button', keyed=.0035), 'stiffness': .5, 'rest': 1.9}}),
        dict(name='kitchen', model=('brown_white_kitchen', dict(leg=-2.5)), at=place([-.665, 1.135, .158]), yaw=60),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)), views=views('bin_lid_up'),
)


def success(r):
    q = r.angle('bin/lid')
    way = -1e3*np.array([r.angle('bin/button', i) for i in range(len(r.states))])
    return dict(open=q > 85, pressed=way.max() > 3.5, still=abs(q-r.angle('bin/lid', -min(30, len(r.states)))) < 3, was_shut=r.angle('bin/lid', 0) < 3, open_deg=q, deepest_mm=way.max())
