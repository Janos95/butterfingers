"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-12/Mon_Feb_12_15%3A34%3A31_2024/recordings/MP4/28451778.mp4 | 0–4.97 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the lying blue marker upright on its flat end on the wooden desk.
Recording: DROID TRI+52ca9b6a+2024-02-12-15h-34m-31s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The arm reaches into the cream-walled desk niche (0.0-7.5 s), closes onto the 16.2 mm blue dry-erase marker lying flat
on the light oak desk (8.0-8.5 s), lifts and pitches it 90 degrees upright (8.5-16.5 s), sets it down on its flat
bottom end (16.5-17.0 s), opens and retracts cleanly (17.1-21.0 s) while the marker stays standing by itself.

Measured from calibrated room cameras (droid at: desk front-right [0.574, -0.087, -0.021] 4.5 mm, back-right [0.950,
0.067, -0.015] 2.2 mm, purple standing marker height 126 mm at [0.683, 0.021, -0.018], blue marker axis yaw +14.2 deg)
and hand trajectory (grasp tip [0.642, 0.196, -0.013], release tip [0.707, 0.252, +0.054], measured jaw width 16.2 mm).
Guesses: marker mass (0.024 kg), clutter book/box dimensions, outer hallway walls.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.020
YAW = 22.3                                                # desk niche yaw
DESK_FR = (.5744, -.0871)                                 # desk front-right corner

# Blue marker lying flat on desk: +z axis (base -> cap) points along yaw = +14.2 deg
R_M, LEN_M = .0081, .108
MYAW = np.radians(14.2)
u_ax = np.array([np.cos(MYAW), np.sin(MYAW), 0.])
u_side = np.array([-np.sin(MYAW), np.cos(MYAW), 0.])
Q_LIE = mat_quat(np.column_stack([u_side, [0., 0., 1.], u_ax])).tolist()
# Base (z_loc=0) sits 74 mm ahead of grasp tip [0.642, 0.196] so it touches desk gently at 16.8 s without early drag
BASE_XY = np.array([.6416, .1962]) - .074 * u_ax[:2]

HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0162, full=True, points=.005)))

scene = dict(
    title='Stand the blue marker upright on the desk',
    task='marker_stand_up',
    exposure=.30,
    arm=HAND,
    then=dict(seconds=1.5, move=(0, 0, 0)),
    objects=[
        dict(name='marker', model=('door_blue_marker', dict(r=R_M, length=LEN_M)),
             at=[float(BASE_XY[0]), float(BASE_XY[1]), TOP+R_M+.0003], quat=Q_LIE, **loose('plastic', .024)),
        dict(name='purple', model=('door_blue_marker', dict(r=.0078, length=.126, rgb=(.42, .12, .56))),
             at=[.685, .022, TOP+.0003], **loose('plastic', .024)),
        dict(name='book', model=('old_book', dict(size=(.155, .230, .034), cover=(.14, .28, .44))),
             at=[.545, .405, TOP+.0003], yaw=YAW+8, **loose('paper', .45)),
        dict(name='box', model=('drawer_carton', dict(size=(.22, .20, .14))),
             at=[.75, .56, TOP+.0003], yaw=YAW, **loose('paper', .35)),
        dict(name='desk', model=('niche_desk', dict(width=.96, depth=.52, height=.74)),
             at=[DESK_FR[0], DESK_FR[1], TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('marker_stand_up'),
)


def success(r):
    p = r.points('marker')
    return dict(
        upright=min(r.tilt('marker'), 180-r.tilt('marker')) < 12,                    # starts at 90 deg lying flat; on either end
        on_desk=-.003 < p[:, 2].min()-TOP < .004,
        still=r.speed('marker') < .02,
        put_down=r.falls('marker') < 1.,
        released=r.distance('hand', 'marker') > .05,
        others_stay=all(np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 and r.tilt(n) < 30 for n in ('purple', 'book', 'box')),
        tilt_deg=float(r.tilt('marker')),
    )

# door_blue_marker: blue marker, office, desk
