"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-13/Wed_Dec_13_16%3A18%3A55_2023/recordings/MP4/28451778.mp4 | 0–3.083 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Tip the frosted white wastebasket over onto its side. Recording: DROID TRI+52ca9b6a+2023-12-13-16h-18m-55s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles unedited. It pinches the rim of the upright frosted-white oval wastebasket on the dark dining table (3.6 to 4.3 s, 8 mm measured),
tilts and lowers it smoothly onto its side on the table (6.5 to 10.6 s), releases cleanly (10.9 to 11.8 s), and retracts.
Same room, table (z = -0.012 m), and bin models as black_bin_up and clear_bin_up; rim peaks triangulated to 0.5-1.5 mm from both room cameras.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

TABLE = -.012
HAND = dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=.008, full=True)))

scene = dict(
    title='Tip the white wastebasket over onto its side',
    task='clear_bin_tip',
    exposure=.5,
    real=dict(white_bin=.067),                           # bin pivots on its base edge to tip onto its side (verified in compare.jpg; CoM rises ~67 mm)
    arm=HAND,
    objects=[
        dict(name='white_bin', model='dining_white_bin', at=[.585, -.249, TABLE+.0003], yaw=36.6, **loose('plastic', .28)),
        dict(name='black_bin', model='black_bin', at=[.86, .06, TABLE+.0003], **loose('plastic', .32)),
        dict(name='table', model='dark_dining_table', at=[0, 0, TABLE]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
        dict(name='room', model='dining_bins_room', at=[0, 0, 0]),
    ],
    views=views('clear_bin_tip'),
)


def success(r):
    p = r.points('white_bin')
    hand_clear = float(np.linalg.norm(p - r.frame('hand')[1], axis=1).min())
    b = r.track('black_bin')
    return dict(
        on_side=r.tilt('white_bin') > 70,
        on_table=TABLE-.004 < p[:, 2].min() < TABLE+.010 and .30 < p[:, 0].mean() < 1.60 and -.46 < p[:, 1].mean() < .58,
        still=r.speed('white_bin') < .02,
        released=hand_clear > .03,
        black_stays=float(np.linalg.norm(b[-1] - b[0])) < .06 and r.tilt('black_bin') < 30,
        tilt_deg=round(float(r.tilt('white_bin')), 2),
    )
