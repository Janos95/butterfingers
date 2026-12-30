"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-09-22/Fri_Sep_22_23%3A51%3A00_2023/recordings/MP4/27432424.mp4 | 0–3.933 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the black lid from the tall shaker bottle on the right and set it on the counter. Recording: DROID IPRL+w026bb9b+2023-09-22-23h-51m-00s.

The Franka arm approaches the tall clear shaker bottle standing on the right side of the brown kitchen counter, closes firmly
across the raised white flip-spout block of its unscrewed black lid at 8.0-8.8 s (measured jaw width 34.3 mm, commanded 11.5 mm),
lifts the lid straight off (+6.8 cm through 11.2 s), moves it left-forward over the counter, sets/drops it onto the counter at
14.4-15.0 s, opens cleanly to 85 mm, and retracts through 16.7 s.

Measured: calibrated room camera 27432424 (<= 1 px on arm; cam 28221883 is ~15 px off so only cam 1 + hand pose are used)
gives counter height TOP = 0.068 m, inner L-corner (0.457, -0.584, 0.068) aligned with world X/Y within 1 deg, tall shaker
bottle at (0.578, -0.370, 0.068) height 0.188 m, lid top at z=0.295 m with white flip-spout block centered at hand grasp
(0.558, -0.373, 0.312), spout width 36.5 mm from recorded 34.3 mm measured jaw width (wrist frames 135-195), and counter placement
at (0.644, -0.234, 0.068).
Physics: MU['plastic'] / MU['glaze'] from engine/materials.py; lid 0.065 kg, tall bottle 0.22 kg, short bottle 0.30 kg, bowl 0.22 kg.
Guesses: exact interior cavity depth of the unscrewed shaker lid (12 mm recess) and background prop positions.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU

TOP = 0.068
CORNER = (0.457, -0.584)
BOTTLE = (0.578, -0.3695)                                # tall shaker bottle on the right

scene = dict(
    title='Take the black lid off the shaker bottle and put it down on the counter',
    task='shaker_lid_off',
    exposure=0.55,
    arm=arm(),
    real={'lid': 0.068},
    objects=[
        dict(name='counter', model='brown_kitchen_counter', at=[CORNER[0], CORNER[1], TOP]),
        dict(name='bottle', model='shaker_bottle', at=[BOTTLE[0], BOTTLE[1], TOP + 0.0003],
             mass=0.22, friction=MU['plastic']),
        dict(name='lid', model='shaker_lid', at=[BOTTLE[0], BOTTLE[1], TOP + 0.1808],
             mass=0.065, friction=MU['plastic']),
        dict(name='short_bottle', model=('shaker_bottle', dict(r_bot=.040, r_top=.048, height=.155, powder=.075)),
             at=[0.54, 0.12, TOP + 0.0003], mass=0.30, friction=MU['plastic']),
        dict(name='bowl', model=('small_white_bowl', dict(r=.072, height=.068)),
             at=[0.74, -0.04, TOP + 0.0003], mass=0.22, friction=MU['glaze']),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('shaker_lid_off'),
)


def success(r):
    lid = r.track('lid')
    bot = r.track('bottle')
    d_xy = float(np.linalg.norm(lid[-1, :2] - bot[-1, :2]))
    z_lid = float(r.points('lid')[:, 2].min() - TOP)
    hand = np.linalg.norm(r.points('lid') - r.frame('hand')[1], axis=1).min()
    return dict(
        lid_off=d_xy > 0.10,
        on_counter=abs(z_lid) < 0.012,
        bottle_stands=r.tilt('bottle') < 30 and float(np.linalg.norm(bot[-1, :2] - bot[0, :2])) < .06,
        put_down=r.falls('lid') < 1.3, still=r.speed('lid') < 0.02 and r.speed('bottle') < 0.02,
        released=hand > 0.06,
        others_stand=all(r.tilt(n) < 30 for n in ('short_bottle', 'bowl')),
        lid_dist_m=d_xy,
        lid_z_mm=1e3 * z_lid,
        hand_mm=1e3 * hand,
    )
