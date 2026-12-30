"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-14/Tue_Nov_14_15%3A45%3A23_2023/recordings/MP4/20252535.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the fallen paper coffee cup upright on the white window counter. Recording: DROID TRI+52ca9b6a+2023-11-14-15h-45m-23s
(cleaner sibling of 15h-29m-25s: exact same counter and lying paper cup, 46 deg top-down grasp at z = 10.3 cm instead of 71 deg sideways at z = 8.4 cm where the wider Franka hand hits the counter; a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 3: white quartz office kitchen island counter beside a bright sunlit floor-to-ceiling window, with dark wood lower cabinets and a tall natural-wood dispenser box.
A disposable patterned paper coffee cup lies on its side near the front edge of the counter. The gripper approaches the open rim from above-side, inserts one jaw inside
and closes on the upper rim wall at 5.8-6.1 s, lifts and rotates the cup 90 degrees upright (6.5-10.0 s), sets it flat on its base on the counter (11.2-11.8 s), and releases cleanly by 12.2 s.

Measurements: camera fit via `the recorded path fix` (1.0 px on both room cameras, verified with `droid over`). Counter height, lying cup pose, and background dispenser box aligned against room1, room2, and wrist frames via `camera overlays`.
Guesses: paper cup mass (0.022 kg), background wooden dispenser box and upright paper cup.
Not there: small clear bag, spoons, and mug far from the cup (clear of arm path).
Camera check of 2026-12-23: both room cameras (20252535, 25947356) are about 27 px off. The scene stands about 4 cm off against the arm, mostly in height (3.4). This sim is no
proof of how close the replay is to the video. To be rebuilt with better cameras.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import TRI, views
from engine.materials import loose

COUNTER_Z = .022
COUNTER_YAW = -16.0
CUP_R_TOP = .039
CUP_R_BOT = .028
CUP_H = .108


def _lying_cup(rim_x, rim_y, az_deg):
    """Place cup lying on COUNTER_Z with open rim center at (rim_x, rim_y) and axis from base->rim along az_deg."""
    az = np.radians(az_deg)
    taper = np.arctan2(CUP_R_TOP - CUP_R_BOT, CUP_H)
    uz = np.array([np.cos(taper)*np.cos(az), np.cos(taper)*np.sin(az), np.sin(taper)])
    ux = np.array([-np.sin(az), np.cos(az), 0.])
    uy = np.cross(uz, ux)
    R = np.column_stack([ux, uy, uz])
    z_bot = COUNTER_Z + CUP_R_BOT * np.cos(taper) + .0025
    base_xy = np.array([rim_x, rim_y]) - CUP_H * uz[:2]
    return [float(base_xy[0]), float(base_xy[1]), float(z_bot)], mat_quat(R).tolist()


CUP_AT, CUP_QUAT = _lying_cup(.418, -.033, 118.0)

scene = dict(
    title='Stand the paper coffee cup upright on the counter',
    task='cup_right_up',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.0045, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='counter', model='window_counter', at=[.32, .10, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='cup', model=('window_paper_cup', dict(r_bot=CUP_R_BOT, r_top=CUP_R_TOP, h=CUP_H, wall=.0020, rim=.0012, dense=True)), at=CUP_AT, quat=CUP_QUAT, **loose('paper', .022)),
        dict(name='bg_cup', model='window_paper_cup', at=[.52, .45, COUNTER_Z+.0003]),
        dict(name='utensil_box', model='utensil_box', at=[.86, -.08, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('cup_right_up'),
    then=dict(seconds=1., move=(0, 0, 0)),
)


def success(r):
    cp = r.points('cup')
    return dict(
        upright=r.tilt('cup') < 12,
        on_counter=-.003 < cp[:, 2].min() - COUNTER_Z < .010,
        still=r.speed('cup') < .03,
        hand_clear=np.linalg.norm(cp - r.frame('hand')[1], axis=1).min() > .03,
        tilt_deg=round(float(r.tilt('cup')), 1),
    )

# things.py: window_paper_cup | paper coffee cup | kitchen | rim
