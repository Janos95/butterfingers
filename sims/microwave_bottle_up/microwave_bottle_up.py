"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-11/Thu_Jan_11_11%3A28%3A09_2024/recordings/MP4/20252535.mp4 | 0–4.133 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the blue-labeled bottle upright on top of the white microwave.
Recording: DROID TRI+52ca9b6a+2024-01-11-11h-28m-09s (CC-BY 4.0).

A cylindrical blue-and-white cleaner bottle lies on its side on top of a white Whirlpool countertop microwave.
The gripper closes around its 54.5 mm body at 6.5 s, lifts and rotates it 90 deg upright, sets it standing cleanly
on top of the microwave at 13.5 s, and releases it at 14.0-14.5 s.

Measured: droid at on room1/room2 (2.6-11.7 mm ray miss) gives microwave front-left top (0.581, 0.380, 0.267),
front-right top (0.453, -0.090, 0.271), bottle cap (0.695, -0.071, 0.324), bottle base (0.514, 0.008, 0.295);
microwave top z=0.302 m (grasp z=0.330 - 0.0273), bottle diameter 54.5 mm, height 195 mm.
Physics: loose('plastic', 0.24) from engine/materials.py; <= 5 mm vertex rings along the full cylinder.
ready --physics: DOUBTFUL microwave_bottle_up: start 23/32 with the bottle off by 5 mm and 4 deg; friction x0.7: 1/8;
  extent bottle rises 0 mm, about 35 by the way of the recorded hand (bottle origin is at its base, which stands on the microwave top).
Guesses: bottle weight (0.24 kg, partly full), kitchen counter and background wall dimensions.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

MW_TOP = 0.294
MW_AT = (0.688, 0.098)

scene = dict(
    title='Stand the bottle upright on top of the microwave',
    task='microwave_bottle_up',
    arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=0.0545, full=True, points=0.005))),
    objects=[
        dict(name='room', model=('microwave_room', dict(mw_at=MW_AT, mw_yaw=-105.2, mw_top=MW_TOP)), at=[0, 0, 0]),
        dict(name='bottle', model='blue_bottle', at=[0.495, 0.019, MW_TOP + 0.0274], quat=[0.69544, -0.12794, 0.69544, 0.12794], **loose('plastic', 0.24)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('microwave_bottle_up'),
)


def success(r):
    pts = r.points('bottle')
    c = r.frame('bottle')[1]
    return dict(
        upright=r.tilt('bottle') < 12,
        on_microwave=abs(float(pts[:, 2].min()) - MW_TOP) < 0.008 and float(np.linalg.norm(c[:2] - np.array(MW_AT))) < 0.28,
        still=r.speed('bottle', last=0.3) < 0.04,
        put_down=r.falls('bottle') < 1.,
        released=r.distance('hand', 'bottle') > 0.04,
        tilt_deg=r.tilt('bottle'),
    )
