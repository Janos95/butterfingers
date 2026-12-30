"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-23/Tue_May_23_19%3A38%3A07_2023/recordings/MP4/23897859.mp4 | 0–5.767 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the wooden block in the long right slot of the organizer box. Recording: DROID ILIAD+7ae1bcff+2023-05-23-19h-38m-07s (a person teleoperates a Franka, CC-BY 4.0).

The Franka descends over the 3-hole rectangular wooden block on the light wood workshop table, grips it squarely across its 39.1 mm width at 13.1 to 13.5 s, lifts it over the open white-and-black organizer case, aligns and lowers it straight into the long rectangular slot along the hinge (right side of the organizer box as seen from the outside policy camera), releases at 22.6 to 22.9 s, and retracts cleanly by 25.1 s.

Measured: calibrated room cameras 23897859 and 27904255 (<= 1 px arm outline fit) give tabletop TOP = -0.073 m, wooden block centered at (0.595, -0.112) yaw +16 deg (length 118 mm, measured grip width 39.1 mm, height 22 mm), and organizer case long slot centered at release block pose (0.395, -0.423) yaw -103 deg.
ready --physics note: PASS (replay ok, start 31/32, friction x0.7 8/8, x1.5 8/8, width 38.7 vs 39.1 mm, extent 107 vs 107 mm); HARD TO SEE from outside: hand 0.46, at best 0.59 (arm starts above upper frame edge; block is 1.00 at start and 1.00 at goal).
Guesses: block mass (0.065 kg), case mass (fixed on table), exact tabletop prop positions.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.073
# Organizer case yaw = -103 deg (so its local +y aligns with the placed block's long axis at -103+90 = -13 deg?
# Wait: in black_case, the target slot has long axis along local Y (y in [-0.088, +0.052], center y=-0.018, x=-0.038).
# At release, block long axis (hand y_ax) is [-0.222, -0.947] -> angle = -103.2 deg!
# So local +Y of case should point along -103.2 deg -> local +X of case points along -103.2 - 90 = -193.2 deg = +166.8 deg!
CASE_YAW = 166.8
_c, _s = np.cos(np.radians(CASE_YAW)), np.sin(np.radians(CASE_YAW))
# Slot center in case local coords is (-0.038, -0.018); place case so slot center sits right at (0.395, -0.423)!
SLOT_WORLD = np.array([.395, -.423])
_slot_off = np.array([_c * (-.038) - _s * (-.018), _s * (-.038) + _c * (-.018)])
CASE_XY = (SLOT_WORLD - _slot_off).tolist()

scene = dict(
    title='Lay the wooden block flat in the long right slot of the organizer box',
    task='block_in_case',
    exposure=.50,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0391, full=True, points=.005))),
    objects=[
        dict(name='table', model=('wood_office_table', dict(x0=-.35, x1=.55, y0=-.65, y1=.75)), at=[.55, -.15, TOP]),
        dict(name='case', model='black_case', at=[CASE_XY[0], CASE_XY[1], TOP + .0002], yaw=CASE_YAW),
        dict(name='block', model='toothbrush_wood_block', at=[.595, -.112, TOP + .0003], yaw=16., **loose('wood', .065)),
        dict(name='teapot', model='red_teapot', at=[.563, .093, TOP + .0003], yaw=-40., **loose('plastic', .11)),
        dict(name='bolt', model=('foam_can', dict(r=.014, height=.068, body=(.92, .76, .08), cap=(.92, .76, .08), top=.012, label=(.92, .76, .08))),
             at=[.448, -.021, TOP + .0143], quat=[.7071, 0., .7071, 0.], **loose('plastic', .035)),
        dict(name='tape', model=('block', dict(size=(.056, .052, .032), r=.006, rgb=(.94, .78, .08), rough=.35)),
             at=[.356, -.101, TOP + .0003], yaw=30., **loose('plastic', .09)),
        dict(name='whiteboard', model='toothbrush_whiteboard', at=[.82, -.12, TOP + .0002], yaw=172.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('block_in_case'),
)


def success(r):
    pts = r.points('block', 'case')
    # Target slot in case local frame: x in [-0.068, -0.008], y in [-0.088, +0.052], floor z = 0.018
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    in_slot = (-.076 < cx < -.002) and (-.096 < cy < .060) and (.012 < z_min < .034) and (z_max < .065)
    hand_d = float(np.linalg.norm(r.points('block') - r.frame('hand')[1], axis=1).min())
    return dict(
        in_slot=in_slot,
        flat=abs(r.frame('block')[0][2, 2]) > np.cos(np.radians(18)),
        still=r.speed('block') < .02,
        put_down=r.falls('block') < 1.,
        away=hand_d > .06,
        cx_mm=1e3 * cx,
        cy_mm=1e3 * cy,
    )
