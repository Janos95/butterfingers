"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-05/Mon_Feb__5_14%3A03%3A41_2024/recordings/MP4/20252535.mp4 | 0–3.517 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the top kitchen drawer in the green-wall modern kitchen. Recording: DROID TRI+52ca9b6a+2024-02-05-14h-03m-41s.

Keeping its jaws wide open (85.4 mm), the arm lowers one finger behind the horizontal stainless bar handle of the top
charcoal cutlery drawer at 5.5-6.8 s, pulls the drawer smoothly open by ~11 cm from 6.8 s to 10.5 s, and retracts clear
through 14.9 s.
Measured: both calibrated room cameras (20252535, 25947356) give countertop height (TOP = 0.093 m, 5.0 mm ray gap),
microwave height (7.0 mm gap), and drawer pull direction (+19 deg); matches Rank 2047 recorded 2 min later on the same
cabinet.
Guesses: drawer mass (4.5 kg) and metal runner friction (slide('runner')), cutlery interior, background kitchen walls.
"""
from models.scenes.robot_views import arm, views
from engine.materials import slide

TOP = 0.093
CAB_AT = [0.508, -0.032, TOP]
CAB_YAW = 19.0

scene = dict(
    title='Open the top kitchen drawer at least 8 cm',
    task='green_drawer_open',
    exposure=-0.25,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    real={'kitchen/drawer': 0.11},
    objects=[
        dict(name='kitchen', model='faucet_green_kitchen', at=CAB_AT, yaw=CAB_YAW,
             joints={'drawer': slide(4.5, 'runner', q0=0.0)}),
        dict(name='room', model='green_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('green_drawer_open'),
)


def success(r):
    q0, q = r.angle('kitchen/drawer', 0), r.angle('kitchen/drawer')
    return dict(
        open=(q - q0) > 0.075,
        still=abs(q - r.angle('kitchen/drawer', -min(30, len(r.states)))) < 0.002,
        pulled_mm=1e3 * (q - q0),
    )
