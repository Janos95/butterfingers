"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-10-21/Sat_Oct_21_19%3A10%3A31_2023/recordings/MP4/22008760.mp4 | 0–2.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the light blue toy brick into the open drawer and close the drawer.
Recording: DROID AUTOLab+0d4edc83+2023-10-21-19h-10m-31s.

The arm picks up the light blue 2x4 Duplo brick across its long side (62.9 mm measured jaw width) from the wooden
workbench top at 3.6-4.0 s, lowers it into the open middle steel drawer and releases at 5.3-5.6 s, then moves back
with open jaws and pushes the drawer smoothly shut from 7.2 s to 8.9 s (~18 cm travel).
Measured: both calibrated room cameras (22008760, 24400334) give the light blue brick (3.2 mm ray gap) and open
drawer front corners (1.2-2.3 mm ray gap, width 445 mm, yaw +5.7 deg); refined against real frames with camera overlays.
Guesses: brick mass (0.025 kg), drawer mass (4.0 kg) and metal runner friction, background props and room walls.
Visibility: HARD TO SEE from outside for brick at its goal (0.14) because the brick ends inside the closed opaque drawer.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP = 0.189
WB_AT = [0.606, 0.045, TOP]
WB_YAW = 5.7

scene = dict(
    title='Put the light blue block in the open drawer and close the drawer',
    task='brick_in_drawer',
    exposure=0.35,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=0.063, full=True, points=.005))),
    real={'workbench/drawer': 0.175},
    objects=[
        dict(name='workbench', model='workbench_cab', at=WB_AT, yaw=WB_YAW,
             joints={'drawer': slide(4.0, 'runner', q0=0.175)}),
        dict(name='brick', model=('duplo_brick', dict(rgb=(.14, .65, .88))),
             at=[0.668, 0.131, TOP + 0.0004], yaw=68.0, **loose('plastic', 0.025)),
        dict(name='room', model='workbench_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('brick_in_drawer'),
)


def success(r):
    q0, q = r.angle('workbench/drawer', 0), r.angle('workbench/drawer')
    b = r.points('brick', of='workbench/drawer')
    in_drawer = (0.01 < b[:, 0].min() and b[:, 0].max() < 0.52
                 and -0.22 < b[:, 1].min() and b[:, 1].max() < 0.22
                 and -0.17 < b[:, 2].min() and b[:, 2].max() < -0.04)
    return dict(
        put_down=r.falls('brick') < 1.3,
        in_drawer=bool(in_drawer),
        shut=q < 0.020,
        still=abs(q - r.angle('workbench/drawer', -min(30, len(r.states)))) < 0.002 and r.speed('brick') < 0.05,
        pushed_mm=1e3 * (q0 - q),
    )
