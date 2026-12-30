"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-09-04/Mon_Sep__4_19%3A29%3A54_2023/recordings/MP4/22008760.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the stubby black-and-yellow screwdriver into the open top drawer and close the drawer.
Recording: DROID AUTOLab+84bd5053+2023-09-04-19h-29m-54s.

The arm picks up the stubby yellow-and-black screwdriver from the wooden butcher-block top of the rolling steel tool
cabinet at 4.7-5.1 s (34.0 mm measured jaw width), carries it over the open top drawer and drops it in at 5.8-6.4 s,
closes its jaws at 8.5-9.2 s, pushes the top drawer smoothly shut from 9.2 s to 11.6 s (~30 cm travel), then opens
and retracts through 12.7 s.
Measured: both calibrated room cameras (22008760, 24400334) give the butcher-block top, screwdriver shaft/butt
(0.7 mm ray gap), and drawer opening; positions refined against real frames with camera overlays.
Guesses: screwdriver mass (0.075 kg), drawer mass (5.0 kg) and metal runner friction, fixed interior tool bed, room walls.
Visibility: HARD TO SEE from outside for driver at its goal (0.0) because the screwdriver ends inside the closed opaque drawer.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP = 0.096
CAB_AT = [0.605, 0.070, TOP]
CAB_YAW = 0.0

scene = dict(
    title='Put the screwdriver in the open drawer and close the drawer',
    task='driver_in_drawer',
    exposure=0.45,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=0.034, full=True, points=.005))),
    real={'cabinet/drawer': 0.31},
    objects=[
        dict(name='cabinet', model='tool_cabinet', at=CAB_AT, yaw=CAB_YAW,
             joints={'drawer': slide(5.0, 'runner', q0=0.31)}),
        dict(name='driver', model='stubby_driver', at=[0.657, 0.115, TOP + 0.0004], yaw=-23.5,
             **loose('plastic', 0.075)),
        dict(name='room', model='tool_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('driver_in_drawer'),
)


def success(r):
    q0, q = r.angle('cabinet/drawer', 0), r.angle('cabinet/drawer')
    d = r.points('driver', of='cabinet/drawer')
    in_drawer = (0.01 < d[:, 0].min() and d[:, 0].max() < 0.45
                 and -0.30 < d[:, 1].min() and d[:, 1].max() < 0.30
                 and -0.17 < d[:, 2].min() and d[:, 2].max() < -0.04)
    hand_clear = np.linalg.norm(r.points('driver') - r.frame('hand')[1], axis=1).min() > 0.05
    return dict(
        put_down=r.falls('driver') < 1.9,
        in_drawer=bool(in_drawer),
        shut=q < 0.025,
        still=abs(q - r.angle('cabinet/drawer', -min(30, len(r.states)))) < 0.002 and r.speed('driver') < 0.05,
        hand_clear=bool(hand_clear),
        pushed_mm=1e3 * (q0 - q),
    )
