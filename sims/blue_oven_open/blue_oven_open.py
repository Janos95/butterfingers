"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-10/Mon_Jul_10_20%3A57%3A49_2023/recordings/MP4/25455306.mp4 | 0–3.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the light-blue breakfast toaster oven door. Recording: DROID PennPAL+acda9df3+2023-07-10-20h-57m-49s (14.3 s, a person teleoperates a Franka, CC-BY 4.0).

The arm approaches with open jaws (85 mm throughout), dips behind the top edge of the bottom-hinged glass door (which starts propped open ~23 deg by a soft plush pear in the video),
pushes the door outward and downward to flat horizontal (~88 deg, 7.5 to 10.5 s), and retracts cleanly by 13 s.
Measured in calibrated room cameras (refit.json, ~1-2 px) and verified with camera overlays against room1, room2, and wrist views.
Guesses: door hinge stiffness/damping from engine/materials.py (hinge plain/stiff), masses of tabletop props, room behind cameras.
Not as in the video: the soft plush green pear propping the door open at the start (omitted; door starts at its measured propped angle), plush pineapple on top of the oven,
and transparent glass (rendered pale and solid).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

TOP = .002                                               # white table surface z in robot frame
# Oven front-center of cavity on table; yaw of +x (into oven) = 27.5 deg
# Triangulated from 1@3 & 2@3 and aligned to wrist contact (0@112) via camera overlays
OVEN_YAW = 26.5
OVEN_AT = [.625, .028, TOP]
TABLE_YAW = -17.0
TABLE_AT = [.31, -.05, TOP]

scene = dict(
    title='Open the light-blue toaster oven door at least 75 degrees',
    task='blue_oven_open',
    exposure=.3,
    arm=arm(),
    objects=[
        dict(name='table', model='breakfast_table', at=TABLE_AT, yaw=TABLE_YAW),
        dict(name='oven', model='breakfast_oven', at=OVEN_AT, yaw=OVEN_YAW,
             joints={'door': dict(hinge(.35, .14, 'stiff'), angle=31.)}),
        dict(name='burger', model='toy_burger', at=[.700, .068, TOP + .0748], **loose('plastic', .06)),
        dict(name='tray', model='breakfast_black_tray', at=[.40, -.23, TOP + .0003], yaw=-26., **loose('plastic', .11)),
        dict(name='plate', model='grey_plate', at=[.85, .28, TOP + .0003], **loose('plastic', .09)),
        dict(name='cup_green', model=('small_toy_cup', dict(rgb=(.06, .48, .18))), at=[.49, -.37, TOP + .0003], **loose('plastic', .05)),
        dict(name='cup_orange', model=('small_toy_cup', dict(rgb=(.88, .38, .05))), at=[.58, -.43, TOP + .0003], **loose('plastic', .05)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_oven_open'),
)


def success(r):
    q = r.angle('oven/door')
    return dict(
        open=q > 75,
        still=r.speed('oven/door', last=.5) < .05,
        hand_clear=np.linalg.norm(r.points('oven/door') - r.frame('hand')[1], axis=1).min() > .03,
        tray_stays=r.tilt('tray') < 30,
        opened_deg=q - r.angle('oven/door', 0),
    )

# things.py: toy_burger, toy burger, k, none
# things.py: breakfast_black_tray, black tray, k, tray
# things.py: grey_plate, grey plate, k, plate
# things.py: small_toy_cup, plastic cup, k, none
