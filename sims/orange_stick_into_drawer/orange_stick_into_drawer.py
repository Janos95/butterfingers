"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-13/Mon_Nov_13_15%3A55%3A22_2023/recordings/MP4/20252535.mp4 | 0–3.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the orange packet from the round tray and put it into the open drawer. Recording: DROID TRI+52ca9b6a+2023-11-13-15h-55m-22s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 3: white quartz office kitchen island counter beside a bright sunlit window, with an open white under-counter drawer pulled out below the front edge.
Two bright orange wrapped sticks rest in a round grey-and-white turntable tray on the counter. The gripper descends onto the near orange stick, pinches it at 5.5-6.0 s,
lifts it clear of the tray rim, carries it forward past the counter edge, lowers it into the open drawer (10.5-11.8 s), and releases cleanly by 12.2 s.

Measurements: pre-fitted room cameras (refit=True). Counter height, open drawer bounds, round tray, and orange stick aligned against room1, room2, and wrist frames via `camera overlays`.
Guesses: orange stick mass (0.015 kg), round tray and background second stick/cup.
Not there: small tea packets already stacked inside the drawer (drawer floor raised slightly to match top of stack).
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import loose

COUNTER_Z = .130
COUNTER_YAW = -16.0
TRAY_AT = [.70, -.23, COUNTER_Z]
BAR_AT = [.680, -.166, COUNTER_Z + .0090]
DRAWER_XY = [.356, -.043]

scene = dict(
    title='Put the near orange stick from the tray into the open drawer',
    task='orange_stick_into_drawer',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.011, full=True)), wrist=TRI),
    objects=[
        dict(name='counter', model=('window_counter', dict(drawer=True, drawer_y=-.02, drawer_pull=.30)), at=[.495, -.05, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='tray', model='round_tray', at=[TRAY_AT[0], TRAY_AT[1], COUNTER_Z + .0005]),
        dict(name='bar', model='orange_bar', at=[BAR_AT[0], BAR_AT[1], COUNTER_Z + .0090], yaw=162., **loose('plastic', .015)),
        dict(name='bar2', model='orange_bar', at=[.74, -.28, COUNTER_Z + .0090], yaw=125.),
        dict(name='bg_cup', model='window_paper_cup', at=[.62, -.32, COUNTER_Z + .0090]),
        dict(name='utensil_box', model='utensil_box', at=[.88, .16, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('orange_stick_into_drawer'),
)


def success(r):
    bp = r.points('bar')
    cx, cy = bp[:, 0].mean(), bp[:, 1].mean()
    return dict(
        put_down=r.falls('bar') < 1.,
        in_drawer=abs(cx - DRAWER_XY[0]) < .16 and abs(cy - DRAWER_XY[1]) < .18 and bp[:, 2].max() < COUNTER_Z - .03,
        still=r.speed('bar') < .03,
        hand_clear=np.linalg.norm(bp - r.frame('hand')[1], axis=1).min() > .03,
    )

# things.py: orange_bar | orange wrapped stick | kitchen | body
