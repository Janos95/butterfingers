"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-04-18/Tue_Apr_18_15_35_32_2023/recordings/MP4/20540549.mp4 | 0–3.467 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the black mug across the desk.
Recording: DROID REAL+4dbb5646+2023-04-18-15h-35m-32s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

On a clean bright-white office desk in the REAL lab, a matte-black ceramic mug with a white interior stands upright
beside a wooden marker with an orange cap. The arm lowers over the black mug, pinches its rim in one crisp grasp
(4.0-12.5 s, measured jaw width 8.5 mm), lifts it ~10 cm, carries it ~28 cm across the desk, sets it upright on the
white desktop (11.5-12.5 s), releases cleanly, and retracts clear by 14.7 s.

Measured from both calibrated room cameras (0 px arm fit): white office desk TOP=-0.226 (orange marker triangulated
at [0.374, 0.040, -0.220], 0.4 mm err), black mug (r=4.4 cm, h=10.2 cm) starts at [0.443, 0.112, TOP] (rim at
[0.475, 0.084, -0.124], matching recorded rim grasp [0.475, 0.084, -0.120]) and ends near [0.57, -0.16, TOP].
Guesses: weights (black mug 0.34 kg, marker 0.015 kg), room walls and desk legs.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

DESK_Z = -.226
MUG_XY = (.443, .112)
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.009, full=True, points=.005)))

scene = dict(
    title='Move the black mug at least 16 cm across the desk',
    task='desk_mug_move',
    exposure=.5,
    arm=HAND,
    objects=[
        dict(name='mug', model='office_mug_black', at=[*MUG_XY, DESK_Z + .0002], yaw=150., **loose('glaze', .34)),
        dict(name='marker', model='wooden_orange_marker', at=[.374, .040, DESK_Z + .0002], yaw=-35., **loose('wood', .015)),
        dict(name='desk', model='office_mug_desk', at=[.640, .050, DESK_Z], yaw=2.),
        dict(name='stand', model='cafe_stand', at=[0, 0, 0]),
        dict(name='room', model='cafe_room', at=[0, 0, 0]),
    ],
    views=views('desk_mug_move'),
)


def success(r):
    m = r.points('mug')
    tr = r.track('mug')
    dist = float(np.hypot(*(tr[-1, :2] - tr[0, :2])))
    m_low = float(m[:, 2].min()) - DESK_Z
    hand = float(np.linalg.norm(m - r.frame('hand')[1], axis=1).min())
    return dict(
        moved=dist > .16,
        on_desk=-.005 < m_low < .010,
        rests=settled(r, 'mug'),
        hand_clear=hand > .05,
        put_down=r.falls('mug') < 1.,
        still=r.speed('mug') < .03,
        moved_mm=1e3 * dist,
        mug_z_mm=1e3 * m_low,
    )
