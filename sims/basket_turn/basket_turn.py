"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-02/Tue_Jan__2_16%3A04%3A00_2024/recordings/MP4/28451778.mp4 | 0–2.367 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the white laundry basket counterclockwise on the bed. Recording: DROID TRI+52ca9b6a+2024-01-02-16h-04m-00s (cleaner 10.0 s single-grasp 23 mm sibling of listed 16h-03m-39s, CC-BY 4.0).

The arm takes the recorded joint angles unedited. It grasps the rolled rim lip of the upright white slotted laundry basket on the plaid bed (2.8 to 3.3 s, 23 mm measured),
rotates it counterclockwise roughly 80 degrees on the bed (3.5 to 7.2 s), releases cleanly (7.3 to 8.2 s), and retracts.
Same room (bed z = -0.098 m) and basket model as basket_up. Guesses: basket mass 0.65 kg.
Replay overlap: Robotiq 1.00 mm (brief pinch spike at 6.13 s), Franka 0.91 mm.
"""
import numpy as np

from models.scenes import turn_angle

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

BED_Z = -.098
HAND = dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.022, full=True, points=.005)))

scene = dict(
    title='Turn the white laundry basket counterclockwise by at least 45 degrees',
    task='basket_turn',
    exposure=.55,
    arm=HAND,
    objects=[
        dict(name='basket', model='white_laundry_basket', at=[.705, -.115, BED_Z+.0005], yaw=42., **loose('plastic', .65)),
        dict(name='room', model='ironing_bedroom', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('basket_turn'),
)


def success(r):
    p = r.points('basket')
    hand_clear = float(np.linalg.norm(p - r.frame('hand')[1], axis=1).min())
    dyaw = turn_angle.degrees(r, 'basket')
    return dict(
        turned=dyaw > 45,
        upright=r.tilt('basket') < 12,
        on_bed=BED_Z-.006 < p[:, 2].min() < BED_Z+.014 and .25 < p[:, 0].mean() < 1.85 and -.95 < p[:, 1].mean() < .65,
        still=r.speed('basket') < .03,
        released=hand_clear > .03,
        dyaw_deg=round(dyaw, 1),
    )
