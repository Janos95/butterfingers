"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-12/Thu_Oct_12_10%3A52%3A36_2023/recordings/MP4/28451778.mp4 | 0–3.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Place the white mug lying on the table upright. Recording: DROID TRI+a8754edb+2023-10-12-10h-52m-36s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The open gripper approaches the off-white mug lying on its side between a blue bowl of beads and a dark teal mug, grasps its rim
(10.6-13.7 s, 1-5 mm held width), rotates it 90 degrees upright onto its base, opens cleanly (13.7-14.5 s), and lifts away (14.5-16.4 s).
Table height TOP = -0.014 m (fitted from room cameras and confirmed by upright mug landing at (712.5, 8.5) mm vs real (711.7, 6.4) mm). Upright mug rim measured at
(0.706, 0.004, +0.077 m, r = 41 mm, height = 108 mm).
Surrounding loose items (blue bowl, dark mug, sticky-note pad, wooden cube) are placed from calibrated room cameras and kept clear of the mug's path.
Guesses: mug mass (0.26 kg, ceramic glaze), wall thickness (3.4 mm), background room details.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.014
R_MUG = .0410


def lying_quat(yaw_deg=90., roll_deg=10.):
    """Mug lying on its side: +z_mug (open mouth) points horizontally along yaw_deg (90 = +y), handle (+x_mug) points to +x tilted up by roll_deg."""
    y, r = np.radians(yaw_deg), np.radians(roll_deg)
    # Local z -> horizontal direction (cos y, sin y, 0)
    uz = np.array([np.cos(y), np.sin(y), 0.])
    # Horizontal perpendicular to right of uz: (sin y, -cos y, 0); tilt handle slightly up
    right = np.array([np.sin(y), -np.cos(y), 0.])
    ux = np.cos(r)*right + np.sin(r)*np.array([0., 0., 1.])
    uy = np.cross(uz, ux)
    return mat_quat(np.column_stack([ux, uy, uz])).tolist()


scene = dict(
    title='Stand the white mug upright on the table',
    task='white_mug_upright',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0034, full=True))),
    objects=[
        dict(name='table', model='sorter_table', at=[0, 0, TOP]),
        dict(name='mug', model='sorter_white_mug', at=[.616, -.065, TOP+R_MUG+.0005], quat=lying_quat(88., -22.), **loose('glaze', .26)),
        dict(name='bowl', model='sorter_blue_bowl', at=[.620, .135, TOP+.0003], **loose('plastic', .22)),
        dict(name='dark_mug', model='dark_mug', at=[.556, -.232, TOP+.0003], yaw=-25, **loose('glaze', .30)),
        dict(name='notes', model='sticky_pad', at=[.685, -.165, TOP+.0003], yaw=12, **loose('paper', .05)),
        dict(name='cube', model='wood_cube', at=[.605, -.145, TOP+.0003], yaw=18, **loose('wood', .018)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('white_mug_upright'),
)


def success(r):
    p = r.points('mug')
    return dict(
        upright=r.tilt('mug') < 12,
        on_table=abs(p[:, 2].min() - TOP) < .006,
        put_down=r.falls('mug') < 1., still=r.speed('mug', last=.5) < .03,
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .03,
        others_stay=all(r.tilt(n) < 30 for n in ('bowl', 'dark_mug')),
        tilt_deg=round(float(r.tilt('mug')), 1),
    )

# sorter_white_mug, white mug, kitchen/office, mug
# sorter_blue_bowl, blue bowl, kitchen/office, bowl
# dark_mug, dark teal mug, kitchen/office, mug
# sticky_pad, yellow sticky note pad, office, pad
# wood_cube, small wooden block, office, block
