"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-08-23/Wed_Aug_23_20%3A53%3A40_2023/recordings/MP4/25455306.mp4 | 0–3.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the blue marker on the plate. Recording: DROID PennPAL+acda9df3+2023-08-23-20h-53m-40s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand closes across the white barrel of the thick blue-capped Expo marker (7.8-8.2 s, 23.9 mm),
lifts it over the white paper plate, opens (11.2-11.5 s) so it drops onto the plate, and retracts. Table, plate, and marker endpoints were
triangulated in both room cameras (3-6 mm residual); table top height matched to the marker base and fingertip clearance. Guesses: marker
mass (0.024 kg), paper plate mass (0.020 kg); plastic and paper friction from engine/materials.py. Background water bottle, mug stand and
fork tray are static props.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.038
PLATE = (.575, .165)

scene = dict(
    title='Put the blue marker on the plate',
    task='blue_marker_plate',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0239, full=True, points=.005))),
    objects=[
        dict(name='table', model=('grey_conf_table', dict(props='marker')), at=[0, 0, TOP]),
        dict(name='plate', model='paper_plate', at=[*PLATE, TOP+.0003], **loose('paper', .020)),
        dict(name='marker', model='round_expo_marker', at=[.587, .006, TOP+.0122], yaw=150.5, **loose('plastic', .024)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_marker_plate'),
)


def success(r):
    mp = r.points('marker')
    pp = r.points('plate')
    p_ctr = r.frame('plate')[1]
    m_ctr = mp.mean(0)
    dist_xy = float(np.linalg.norm(m_ctr[:2]-p_ctr[:2]))
    z_min = float(mp[:, 2].min()-p_ctr[2])
    hand_d = float(np.linalg.norm(mp-r.frame('hand')[1], axis=1).min())
    return dict(
        on_plate=dist_xy < .095 and .001 < z_min < .025,
        plate_level=r.tilt('plate') < 8 and abs(float(pp[:, 2].min())-TOP) < .010,
        released=hand_d > .04,
        still=r.speed('marker') < .03 and r.speed('plate') < .02,
        put_down=r.falls('marker') < 1.,
        dist_mm=1e3*dist_xy,
        z_mm=1e3*z_min,
        hand_mm=1e3*hand_d,
    )
