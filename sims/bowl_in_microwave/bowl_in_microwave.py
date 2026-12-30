"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-11/Thu_Jan_11_12%3A13%3A15_2024/recordings/MP4/20252535.mp4 | 0–4.283 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the black bowl from on top of the open microwave and place it inside the microwave.
Recording: DROID TRI+52ca9b6a+2024-01-11-12h-13m-15s (CC-BY 4.0).

On the white kitchen corner table, a black plastic bowl holding an open silver foil popcorn pouch sits on top of
an open white Whirlpool microwave. The Robotiq gripper pinches the 6.1 mm rim of the black bowl at 7.8-8.5 s,
lifts it off the microwave top, carries it around the front and into the open microwave cavity through 15.6 s,
sets it down on the turntable, and opens away cleanly at 16.8 s.

Measured: droid at on room1/room2 (2.5-6.7 mm miss) gives bowl center (0.845, 0.302, 0.294), right rim (0.850, 0.204, 0.297),
cavity top-left (0.786, 0.391, 0.258), turntable z=0.045 m; grasp at (0.799, 0.212, 0.335), release at (0.729, 0.189, 0.086).
Physics: loose('plastic', 0.11) from engine/materials.py; 6.0 mm rim matching 6.1 mm measured grip, <= 5 mm rings on rim.
Guesses: bowl+pouch weight (110 g), microwave interior wall thickness and open door angle (100 deg).
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

MW_TOP = 0.291
MW_AT = (0.905, 0.140)
TABLE_Z = -0.045
CAV_Z = TABLE_Z + 0.075  # 0.030 m cavity floor (turntable at 0.038 m)

scene = dict(
    title='Put the black bowl from on top of the microwave into the microwave',
    task='bowl_in_microwave',
    arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=0.0061, full=True, points=0.005))),
    objects=[
        dict(name='room', model=('open_microwave_room', dict(mw_at=MW_AT, mw_yaw=-102., mw_top=MW_TOP, table_z=TABLE_Z, door_deg=108.)), at=[0, 0, 0]),
        # Bowl rim at grasp (0.799, 0.212, 0.335) with jx=(-0.54, -0.80): center sits ~88 mm in (+x, +y) from grasp -> (0.847, 0.283)
        dict(name='bowl', model='ironing_black_bowl', at=[0.850, 0.288, MW_TOP + 0.0002], **loose('plastic', 0.11)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('bowl_in_microwave'),
)


def success(r):
    pts = r.points('bowl')
    c = r.frame('bowl')[1]
    return dict(
        in_microwave=0.62 < float(c[0]) < 1.05 and 0.05 < float(c[1]) < 0.42 and CAV_Z - 0.005 < float(pts[:, 2].min()) < CAV_Z + 0.025,
        still=r.speed('bowl', last=0.3) < 0.04,
        put_down=r.falls('bowl') < 1.,
        released=r.distance('hand', 'bowl') > 0.04,
        bowl_z_mm=1e3 * float(pts[:, 2].min()),
    )
