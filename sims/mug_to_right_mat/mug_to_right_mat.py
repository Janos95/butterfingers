"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-04-27/Thu_Apr_27_15%3A00%3A53_2023/recordings/MP4/23404442.mp4 | 0–2.87 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the white mug onto the other white mat on the dark-blue tablecloth. Recording: DROID IRIS+7dfa2da3+2023-04-27-15h-00m-53s (12.3 s, a person teleoperates a Franka, CC-BY 4.0).

On a dark-blue cloth-covered table with scalloped white paper mats (leveled with slope 0.027,0.003), the arm pinches the ceramic rim of the white mug (6.2 s, 10 mm jaws),
lifts it cleanly ~7 cm off the starting white mat, carries it ~18 cm onto the adjacent white mat (9.6 s), sets it down upright, and retracts clear by 12.2 s.
Measured in calibrated room cameras (refit.json, 2-2 px) and verified via camera overlays against room1, room2, and wrist views.
Guesses: mug mass (0.32 kg) and glaze friction from engine/materials.py, cloth and paper mats modeled rigid.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.140                                              # leveled dark-blue cloth tabletop z
MUG = (.606, -.236)                                      # white mug center on starting white doily
TARGET_MAT = (.819, -.169)                               # target white paper doily center

scene = dict(
    title='Move the white mug to the middle white mat',
    task='mug_to_right_mat',
    exposure=.3,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.010, full=True, points=.005))),
    objects=[
        dict(name='mug', model='serving_white_mug', at=[*MUG, TOP + .0038], yaw=-145., **loose('glaze', .32)),
        dict(name='table', model=('doily_table', dict(left_xy=(-.142, -.062), right_xy=(.159, -.001), far_xy=(.157, .323))), at=[.660, -.168, TOP]),
        dict(name='room', model='wood_corner_room', at=[0, 0, 0]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('mug_to_right_mat'),
)


def success(r):
    p = r.points('mug')
    c = r.frame('mug')[1]
    err = np.linalg.norm(c[:2] - np.array(TARGET_MAT))
    return dict(
        on_mat=err < .115 and -.003 < p[:, 2].min() - TOP < .010,
        upright=settled(r, 'mug'),
        released=np.linalg.norm(p - r.frame('hand')[1], axis=1).min() > .03,
        put_down=r.falls('mug') < 1.,
        still=r.speed('mug') < .03,
        err_mm=1e3 * err,
    )
