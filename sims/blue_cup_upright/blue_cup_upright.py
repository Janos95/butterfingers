"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-06/Wed_Dec__6_19%3A16%3A20_2023/recordings/MP4/23804457.mp4 | 0–3.633 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the blue plastic cup lying on the workshop table upright. Recording: DROID WEIRD+f61abce9+2023-12-06-19h-16m-20s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The open gripper approaches the royal-blue tapered plastic cup lying on its side, grasps its rim cleanly (6.3-11.4 s, 2-7 mm held
width), lifts and rotates it 90 degrees upright, sets it down on the butcher-block wooden table (10.5-11.4 s), opens cleanly (11.4-12.5 s), and withdraws (12.5-15.3 s).
Table height TOP = 0.059 m (measured from tabletop marker at 0.058 m and confirmed by cup contact and upright landing). Upright blue cup rim measured at
(0.721, 0.204, 0.154 m, 2.0 mm miss -> cup height 102 mm, rim radius 40.5 mm, base radius 30.5 mm). Lying cup axis measured from mouth (0.576, 0.237) to base (0.692, 0.242)
with taper tilt 5.6 deg so the side rests flat on the table.
Surrounding tabletop objects (grey canister, red bowl, red mug, markers) placed from calibrated room cameras; scissors and small items outside the path omitted or kept clear.
Guesses: cup mass (0.055 kg, plastic), wall thickness (2.8 mm), background shelving and room layout.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .059
R_BOT, R_TOP, H_CUP = .0305, .0405, .102
TAPER = np.arctan2(R_TOP - R_BOT, H_CUP)


def cup_lying_quat(yaw_deg=178.):
    """Tapered cup lying flat on z = TOP with its open mouth (+z_cup) pointing along yaw_deg and tilted up by TAPER."""
    y = np.radians(yaw_deg)
    uz = np.array([np.cos(y)*np.cos(TAPER), np.sin(y)*np.cos(TAPER), np.sin(TAPER)])
    ux = np.array([-np.sin(y), np.cos(y), 0.])
    uy = np.cross(uz, ux)
    return mat_quat(np.column_stack([ux, uy, uz])).tolist()


scene = dict(
    title='Stand the blue plastic cup upright on the table',
    task='blue_cup_upright',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0028, full=True))),
    objects=[
        dict(name='table', model='sorter_cups_table', at=[0, 0, TOP]),
        dict(name='cup', model='sorter_blue_cup', at=[.693, .236, TOP + R_BOT/np.cos(TAPER) + .0004], quat=cup_lying_quat(180.), **loose('plastic', .055)),
        dict(name='can', model='grey_can', at=[.697, .316, TOP+.0003], **loose('plastic', .12)),
        dict(name='bowl', model='sorter_red_bowl', at=[.585, -.260, TOP+.0003], **loose('plastic', .11)),
        dict(name='mug', model='dark_red_mug', at=[.576, -.419, TOP+.0003], yaw=-15, **loose('glaze', .28)),
        dict(name='marker', model=('sorter_expo_marker', dict(cap_rgb=(.10, .20, .75))), at=[.505, -.033, TOP+.0003], yaw=20, **loose('plastic', .018)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_cup_upright'),
)


def success(r):
    p = r.points('cup')
    return dict(
        upright=r.tilt('cup') < 12,
        on_table=abs(p[:, 2].min() - TOP) < .006,
        put_down=r.falls('cup') < 1., still=r.speed('cup', last=.5) < .03,
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .03,
        others_stay=all(r.tilt(n) < 30 for n in ('can', 'bowl', 'mug')),
        tilt_deg=round(float(r.tilt('cup')), 1),
    )

# sorter_blue_cup, blue plastic cup, kitchen/office, cup
# sorter_red_bowl, red plastic bowl, kitchen/office, bowl
# dark_red_mug, dark red mug, kitchen/office, mug
# grey_can, grey canister, office, can
# sorter_expo_marker, whiteboard marker, office, marker
