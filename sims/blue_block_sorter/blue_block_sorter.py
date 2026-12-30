"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-07/Mon_Aug__7_17%3A02%3A01_2023/recordings/MP4/23404442.mp4 | 0–4.117 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the standing blue wooden block through the square hole of the wooden shape sorting box. Recording: DROID TRI+938130c4+2023-08-07-17h-02m-01s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws grasp the standing dark-blue wooden block (30.5 x 30.5 x 70 mm) at 7.0 s (31.2 mm recorded width), lift it over the 139 mm birch plywood shape-sorting box, align it with the 34.5 mm square hole in the top lid (11.5 to 14.7 s), lower it in and open at 15.0 s so it drops inside the box.
Measured in both calibrated room cameras (refit.json, 1.7-8.8 mm ray agreement): square hole (0.683, -0.062, -0.059), clover hole (0.661, -0.117, -0.058), triangle hole (0.614, -0.067), refined against the hand's insertion path at 14.7 s (within the 4 to 8 mm click accuracy) to box center (0.6654, -0.0932), yaw -100.4 deg, table TOP=-0.198. Tight fit (<2 mm per side clearance, like cube_tray_to_sorter).
Guesses: box mass 0.55 kg, block mass 0.042 kg, wood friction from engine/materials.py. Nearby wooden tray, flask, clear bin, tissue box and plate are static props.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, BOX, YAW, SIDE, DEEP = -.198, (.6654, -.0932), -100.4, .139, .008
BLOCK, BLOCK_YAW = (.4105, .0735), -54.5

THINGS = (
    ('plate', .46, .22, 20),
    ('tissue', .62, .30, 15),
    ('spray', .68, .44, 0),
    ('flask', .52, -.28, 0),
    ('tray', .48, -.08, -32),
)

scene = dict(
    title='Put the blue wooden block from the table through the square hole of the wooden box',
    clearance=1.75,
    task='blue_block_sorter',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0305, full=True, points=.005))),
    objects=[
        dict(name='table', model=('white_meeting_table', dict(things=THINGS)), at=[0, 0, TOP]),
        dict(name='box', model='sorter_box', at=[*BOX, TOP+.0002], yaw=YAW, **loose('wood', .55)),
        dict(name='block', model=('wooden_block', dict(size=(.0305, .0305, .070), r=.0012, rgb=(.02, .14, .56))),
             at=[*BLOCK, TOP+.0002], yaw=BLOCK_YAW, **loose('wood', .042)),
        dict(name='clearbox', model='clear_box', at=[.86, .16, TOP+.0002], yaw=104),
        dict(name='clearlid', model='box_lid', at=[.86, .16, TOP+.1165], yaw=104),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_block_sorter'),
)


def success(r):
    p, (R, box) = r.points('block'), r.frame('box')
    q = (p-box) @ R
    return dict(inside=np.abs(q[:, :2]).max() < SIDE/2 and -.002 < q[:, 2].min() and q[:, 2].max() < SIDE-DEEP,
                still=r.speed('block', last=.5) < .03,
                box_stands=r.tilt('box') < 30,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                top_mm=1e3*(q[:, 2].max()-SIDE+DEEP))
