"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-11/Thu_Jan_11_14%3A19%3A19_2024/recordings/MP4/28451778.mp4 | 0–2.817 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Rotate the green-and-white spray bottle ~90 deg clockwise in place on the blue ironing board.
Recording: DROID TRI+52ca9b6a+2024-01-11-14h-19m-19s (CC-BY 4.0).

The Robotiq 2F-85 gripper descends onto the upright bottle's black trigger head at 4.5-5.0 s (measured width 18.3 mm),
turns the bottle ~90 deg clockwise in place through 9.5 s, opens cleanly at 10.0-11.0 s, and lifts away.

Measured: droid at on room1/room2 (0.5-3.7 mm ray miss) gives bottle base (0.394, -0.119, 0.061), neck (0.389, -0.107, 0.234),
nozzle top (0.379, -0.116, 0.310), ironing board surface z=0.070 m, potholder (0.37, 0.14), spoon (0.28, -0.30), glass (0.38, -0.47).
Physics: loose('plastic', 0.18) from engine/materials.py; 5 mm mesh spacing on trigger head and collar.
ready --physics: DOUBTFUL spray_turn_right: start 24/32 with the bottle off by 5 mm and 4 deg; friction x0.7: 4/8
  (narrow 18.3 mm trigger head requires exact placement within ~4 mm to avoid slipping during the 100 deg turn).
Guesses: bottle weight (0.18 kg, mostly empty), ironing board leg geometry, and bedroom background furniture.
"""
import numpy as np

from models.scenes import turn_angle

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

BOARD_Z = 0.070
BOTTLE_AT = (0.376, -0.088)

scene = dict(
    title='Turn the spray bottle about a quarter turn counterclockwise on the ironing board',
    task='spray_turn_right',
    arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=0.0183, full=True, points=0.005))),
    objects=[
        dict(name='room', model=('ironing_room', dict(board_z=BOARD_Z)), at=[0, 0, 0]),
        dict(name='bottle', model='green_spray_bottle', at=[*BOTTLE_AT, BOARD_Z + 0.0002], yaw=143., **loose('plastic', 0.18)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('spray_turn_right'),
)


def success(r):
    p0, p1 = r.track('bottle')[[0, -1]]
    dyaw = turn_angle.degrees(r, 'bottle')
    move = float(np.linalg.norm(p1[:2] - p0[:2]))
    return dict(
        turned_right=60 < dyaw < 120,
        upright=r.tilt('bottle') < 12,
        stayed=move < 0.08,
        on_board=abs(float(r.points('bottle')[:, 2].min()) - BOARD_Z) < 0.008,
        still=r.speed('bottle', last=0.3) < 0.04,
        released=r.distance('hand', 'bottle') > 0.04,
        dyaw_deg=dyaw,
    )
