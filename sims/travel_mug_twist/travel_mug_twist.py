"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-09/Wed_Aug__9_17%3A13%3A08_2023/recordings/MP4/23404442.mp4 | 0–2.967 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Twist the standing beige travel bottle at least an eighth of a turn counterclockwise on the table. Recording: DROID TRI+938130c4+2023-08-09-17h-13m-08s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. After a brief high air-grasp attempt at 3.5-4.5 s, the jaws lower onto the cylindrical top cap (42 mm diameter) of the standing beige travel mug at 5.8 s, twist the entire standing bottle ~63 deg counter-clockwise in place on the table (6.0 to 10.2 s), and release cleanly at 10.6-11.5 s.
Measured in both calibrated room cameras (refit.json, 0.4-3.7 mm ray agreement): bottle axis (0.556, 0.075), cap top z=+0.067, collar top z=+0.027, base on table z=-0.210 (height 0.277 m); handle loop starts toward +134 deg (yaw -46 deg). Hand path yaw rotates +62.6 deg counter-clockwise between 5.8 s and 10.2 s.
Guesses: bottle mass 0.45 kg (empty/light insulated steel bottle with silicone boot), plastic cap/boot friction from engine/materials.py. Nearby tray, tissue box, laptop and bowls are static props.
"""
import numpy as np

from models.scenes import turn_angle

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.210
MUG, YAW = (.5560, .0750), -46.

THINGS = (
    ('plate', .40, .14, 40),
    ('carton', .64, .34, -30),
    ('tissue', .76, .12, -40),
    ('spray', .46, -.14, 0),
    ('book', .96, .20, 30),
)

scene = dict(
    title='Twist the standing beige bottle at least an eighth of a turn counterclockwise on the table',
    task='travel_mug_twist',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.042, full=True))),
    real={'mug': .03},
    objects=[
        dict(name='table', model=('oval_table_room', dict(things=THINGS, end=1)), at=[0, 0, TOP]),
        dict(name='mug', model='insulated_travel_mug', at=[*MUG, TOP+.0002], yaw=YAW, **loose('plastic', .45)),
        dict(name='tray', model='wood_tray', at=[.56, -.08, TOP+.0002], yaw=-46),
        dict(name='sorter', model='sorter_box', at=[.86, -.04, TOP+.0002], yaw=44),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('travel_mug_twist'),
)


def success(r):
    p0, p1 = r.track('mug')[[0, -1]]
    dtheta = turn_angle.degrees(r, 'mug')
    stands = r.tilt('mug') < 8 and abs(p1[2]-TOP) < .005
    in_place = np.linalg.norm((p1-p0)[:2]) < .08
    still = r.speed('mug', last=.5) < .03
    released = np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min() > .03
    return dict(turned=dtheta > 45, stands=stands, in_place=in_place, still=still, released=released, deg=dtheta)
