"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-02/Tue_Jan__2_17%3A00%3A04_2024/recordings/MP4/28451778.mp4 | 0–3.067 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the clothes iron to face left on the ironing board. Recording: DROID TRI+52ca9b6a+2024-01-02-17h-00m-04s (cleaner 13.0 s single-grasp 36 mm sibling of listed 17h-01m-00s, CC-BY 4.0).

The arm takes the recorded joint angles unedited. It grasps the rear top handle of the white clothes iron resting flat on the blue ironing board
(7.3 to 7.8 s, 36 mm measured), turns it roughly 70 degrees counterclockwise so it points left along the board (8.0 to 11.2 s), releases cleanly (11.3 to 12.0 s), and retracts.
Same room, board (z = -0.038 m), and iron model as iron_down. Guesses: iron mass 0.95 kg.
"""
import numpy as np

from models.scenes import turn_angle

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

BOARD_Z = -.038
HAND = dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.036, full=True)))

scene = dict(
    title='Turn the clothes iron counterclockwise by at least 45 degrees',
    task='iron_counterclockwise',
    exposure=.55,
    arm=HAND,
    objects=[
        dict(name='iron', model='iron', at=[.701, -.199, BOARD_Z+.0003], yaw=-44., **loose('plastic', .95)),
        dict(name='board', model='blue_ironing_board', at=[.80, -.16, BOARD_Z], yaw=12.),
        dict(name='room', model='ironing_bedroom', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('iron_counterclockwise'),
)


def success(r):
    p = r.points('iron')
    hand_clear = float(np.linalg.norm(p - r.frame('hand')[1], axis=1).min())
    dyaw = turn_angle.degrees(r, 'iron')
    return dict(
        turned=dyaw > 45,
        flat=r.tilt('iron') < 12,
        on_board=BOARD_Z-.005 < p[:, 2].min() < BOARD_Z+.010 and .38 < p[:, 0].mean() < 1.22 and -.38 < p[:, 1].mean() < .08,
        still=r.speed('iron') < .02,
        released=hand_clear > .03,
        dyaw_deg=round(dyaw, 1),
    )
