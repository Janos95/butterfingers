"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-04-29/Sat_Apr_29_18%3A29%3A19_2023/recordings/MP4/23748752.mp4 | 0–1.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the black tape on the plate. Recording: DROID PennPAL+06b0ffa5+2023-04-29-18h-29m-19s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. One jaw enters the core of the black duct tape roll while the other closes on its outer wall
(4.1-4.5 s, 23.1 mm), lifts it across to the cream ceramic plate, and opens (6.1-6.4 s) to place it centered on the plate. Tape outer diameter
(117 mm), wall thickness (23 mm), plate diameter (250 mm), and positions were triangulated in both room cameras. Recording ends right after
release; the arm waits 1 s so the tape settles. Guesses: tape roll mass (0.28 kg), ceramic plate mass (0.55 kg); paper and glaze friction
from engine/materials.py.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.048
PLATE = (.505, -.015)

scene = dict(
    title='Put the black tape on the plate',
    task='black_tape_plate',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0231, full=True, points=.005))),
    objects=[
        dict(name='table', model=('speckled_table', dict(props='tape')), at=[0, 0, TOP]),
        dict(name='plate', model='ceramic_plate', at=[*PLATE, TOP+.0003], **loose('glaze', .55)),
        dict(name='tape', model='black_tape_roll', at=[.550, -.273, TOP+.0003], **loose('paper', .28)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, .05)),
    views=views('black_tape_plate'),
)


def success(r):
    tp = r.points('tape')
    pp = r.points('plate')
    p_ctr = r.frame('plate')[1]
    t_ctr = tp.mean(0)
    dist_xy = float(np.linalg.norm(t_ctr[:2]-p_ctr[:2]))
    z_min = float(tp[:, 2].min()-p_ctr[2])
    hand_d = float(np.linalg.norm(tp-r.frame('hand')[1], axis=1).min())
    return dict(
        on_plate=dist_xy < .075 and .002 < z_min < .018,
        tape_flat=settled(r, 'tape'),
        plate_level=r.tilt('plate') < 8 and abs(float(pp[:, 2].min())-TOP) < .010,
        released=hand_d > .03,
        still=r.speed('tape') < .03 and r.speed('plate') < .02,
        put_down=r.falls('tape') < 1.,
        dist_mm=1e3*dist_xy,
        z_mm=1e3*z_min,
        hand_mm=1e3*hand_d,
    )
