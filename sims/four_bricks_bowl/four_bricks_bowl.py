"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-10-14/Sat_Oct_14_21%3A56%3A51_2023/recordings/MP4/22008760.mp4 | 0–6.783 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the four colored toy bricks (red, green, yellow, blue) into the black bowl.
Recording: DROID AUTOLab+5d05c5aa+2023-10-14-21h-56m-51s.

The arm picks up four 2x4 Duplo bricks one by one from the white cubby desk and places them into the matte black bowl:
red brick (upright, 4.8-6.4 s, 33.2 mm), green brick (upside-down, 9.8-12.1 s, 33.2 mm), yellow brick (upright,
17.0-19.0 s, 33.2 mm), and blue brick (lying on its side, 24.6-26.7 s, 26.3 mm), then retracts through 28.8 s.
Measured: both calibrated room cameras (22008760, 24400334) and hand grasp poses give the white desk height
(TABLE = -0.066 m), bowl center, four brick poses, peach (0.1 mm gap) and Rubik's cube (2.4 mm gap); refined with lay.
Guesses: masses (bricks 0.025 kg, bowl 0.22 kg, peach 0.08 kg), background office desk and walls.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -0.066

scene = dict(
    title='Put the red, green, yellow and blue blocks into the black bowl',
    task='four_bricks_bowl',
    exposure=0.25,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=0.032, full=True, points=.005))),
    objects=[
        dict(name='red_brick', model=('duplo_brick', dict(rgb=(.84, .14, .07))),
             at=[0.666, 0.121, TABLE + 0.0004], yaw=6.0, **loose('plastic', 0.025)),
        dict(name='green_brick', model=('duplo_brick', dict(rgb=(.22, .62, .18), upside_down=True)),
             at=[0.726, 0.205, TABLE + 0.0004], yaw=18.0, **loose('plastic', 0.025)),
        dict(name='yellow_brick', model=('duplo_brick', dict(rgb=(.92, .76, .08))),
             at=[0.654, -0.252, TABLE + 0.0004], yaw=1.0, **loose('plastic', 0.025)),
        dict(name='blue_brick', model=('duplo_brick', dict(rgb=(.10, .44, .78), on_side=True)),
             at=[0.648, -0.376, TABLE + 0.0004], yaw=39.0, **loose('plastic', 0.025)),
        dict(name='bowl', model='tool_black_bowl', at=[0.708, -0.062, TABLE + 0.0004], **loose('plastic', 0.22)),
        dict(name='peach', model='peach', at=[0.765, -0.263, TABLE + 0.0004], **loose('plastic', 0.08)),
        dict(name='cube', model='rubiks_cube', at=[0.654, 0.406, TABLE + 0.0004], yaw=20.0),
        dict(name='desk', model='cubby_desk', at=[0.680, 0.000, TABLE], yaw=9.5),
        dict(name='room', model='cubby_room', at=[0, 0, TABLE]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('four_bricks_bowl'),
)


def success(r):
    b_track = r.track('bowl')
    b_pts = r.points('bowl')
    bricks = ('red_brick', 'green_brick', 'yellow_brick', 'blue_brick')
    in_b = {}
    for n in bricks:
        p = r.points(n, of='bowl')
        in_b[n] = bool(np.hypot(*p[:, :2].T).max() < 0.105 and 0.002 < p[:, 2].min() < 0.055 and p[:, 2].max() < 0.095)
    hand_clear = min(np.linalg.norm(r.points(n) - r.frame('hand')[1], axis=1).min() for n in bricks + ('bowl',)) > 0.04
    return dict(
        put_down=all(r.falls(n) < 1.9 for n in bricks),
        all_in_bowl=all(in_b.values()),
        bowl_stays=float(np.linalg.norm(b_track[-1] - b_track[0])) < .06 and abs(b_pts[:, 2].min() - TABLE) < .06 and r.tilt('bowl') < 30,
        still=all(r.speed(n) < 0.04 for n in bricks + ('bowl',)),
        hand_clear=bool(hand_clear),
        in_count=sum(in_b.values()),
    )
