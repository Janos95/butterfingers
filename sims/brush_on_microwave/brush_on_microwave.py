"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-11/Thu_Jan_11_15%3A42%3A18_2024/recordings/MP4/20252535.mp4 | 0–3.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the white and green scrub brush and put it on top of the microwave.
Recording: DROID TRI+52ca9b6a+2024-01-11-15h-42m-18s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0;
original DROID text mislabelled the scrub brush as "stapler").

On the white folding kitchen table in the TRI small house, a compact white-and-green handheld scrub brush lies
upside down on a flat white paper towel right of the white countertop microwave. The arm grasps across the brush's
40 mm rigid body in one crisp grasp (8.0-12.8 s, measured jaw width 40 mm), lifts it ~32 cm onto the flat top of
the white microwave beside a blue soap bottle, sets it flat near the front-right top edge (12.5-13.0 s), releases
cleanly by 13.3 s, and retracts clear by 15.4 s.

Measured from both calibrated room cameras (1 px arm fit): white table TOP=-0.072, white microwave (51.3 x 34.8 x
31.2 cm) at [0.815, 0.425, TOP] yaw=-106.7 deg (top at z=+0.240), scrub brush start [0.478, -0.205, TOP] (matches
recorded grasp [0.478, -0.206, -0.053]), end on microwave top [0.765, 0.019, +0.240].
Guesses: weights (brush 0.08 kg, black bowl 0.14 kg, soap bottle 0.25 kg, black mug 0.38 kg), room walls.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose
from engine.success import settled

TABLE = -.072
MW_W, MW_D, MW_H = .513, .348, .305
MW_AT = (.815, .425)
MW_YAW = -106.7
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.040, full=True, points=.005)))

scene = dict(
    title='Lift the green and white scrub brush onto the raised white surface beside the blue bottle and let go.',
    task='brush_on_microwave',
    exposure=.5,
    arm=HAND,
    objects=[
        dict(name='brush', model='microwave_scrub_brush', at=[.478, -.205, TABLE + .0002], yaw=23., **loose('plastic', .08)),
        dict(name='bowl', model='microwave_black_bowl', at=[.595, .215, TABLE + .0002], **loose('plastic', .14)),
        dict(name='bottle', model='tall_soap_bottle', at=[.865, -.085, TABLE + MW_H + .0004]),
        dict(name='mug', model='microwave_black_mug', at=[.450, -.420, TABLE + .0002], yaw=30., **loose('glaze', .38)),
        dict(name='microwave', model=('white_microwave', dict(width=MW_W, depth=MW_D, height=MW_H, open_deg=0.)),
             at=[*MW_AT, TABLE + .0002], yaw=MW_YAW,
             joints={'door': hinge(1.8, .420, 'stiff')}),
        dict(name='table', model='microwave_white_table', at=[0., 0., TABLE]),
        dict(name='stand', model=('robot_stand', dict(ground=-.76)), at=[0, 0, 0]),
        dict(name='room', model='microwave_table_room', at=[0., 0., 0.]),
    ],
    views=views('brush_on_microwave'),
)


def success(r):
    b = r.points('brush', 'microwave')
    lo, hi = b.min(0), b.max(0)
    hand = float(np.linalg.norm(r.points('brush') - r.frame('hand')[1], axis=1).min())
    return dict(
        on_microwave=-.005 < lo[2] - MW_H < .012 and lo[0] > -.015 and hi[0] < MW_W + .015 and lo[1] > -.035 and hi[1] < MW_D + .015,
        by_itself=settled(r, 'brush'),
        hand_clear=hand > .04,
        put_down=r.falls('brush') < 1.,
        still=r.speed('brush') < .03,
        brush_z_over_mw_mm=1e3 * float(lo[2] - MW_H),
    )
