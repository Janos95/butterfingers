"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-07/Wed_Jun__7_10%3A10%3A39_2023/recordings/MP4/23404442.mp4 | 0–2.12 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the black spoon clockwise on the white conference table. Recording: DROID IRIS+7dfa2da3+2023-06-07-10h-10m-39s (9.1 s, a person teleoperates a Franka, CC-BY 4.0).

In the IRIS meeting room with white conference tables (leveled with slope 0.158,-0.040), the arm approaches the matte-black spoon lying beside a small whiteboard,
grasps its 12.5 mm neck (4.8 s, 13 mm jaws), lifts it ~8 cm off the table, rotates it clockwise (~60 deg) in-hand, sets it cleanly back down (7.6 s), and retracts high by 9.0 s.
Measured in calibrated room cameras (refit.json, 1-3 px) and verified via camera overlays against room1, room2, and wrist views.
Guesses: spoon mass (0.045 kg) and plastic friction from engine/materials.py, room enclosure and lighting.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.232                                              # leveled white conference table z
SPOON = (.585, -.092)                                    # black spoon center on table
SPOON_YAW = -26.                                         # initial yaw (+x toward spoon bowl)

scene = dict(
    title='Turn the black spoon clockwise by at least 35 degrees',
    task='black_spoon_turn',
    exposure=.3,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.013, full=True, points=.005))),
    objects=[
        dict(name='spoon', model='serving_black_spoon', at=[*SPOON, TOP + .0003], yaw=SPOON_YAW, **loose('plastic', .045)),
        dict(name='room', model=('white_meeting_room', dict(table_z=TOP)), at=[0, 0, 0]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('black_spoon_turn'),
)


def _yaw(R):
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def success(r):
    p = r.points('spoon')
    R0, _ = r.frame('spoon', 0)
    R1, _ = r.frame('spoon')
    dyaw = ((_yaw(R1) - _yaw(R0) + 180) % 360) - 180     # negative = clockwise from above
    return dict(
        turned_cw=-dyaw > 35,
        on_table=-.003 < p[:, 2].min() - TOP < .012,
        flat=r.tilt('spoon') < 18,
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .03,
        still=r.speed('spoon') < .03,
        turned_deg=-dyaw,
    )
