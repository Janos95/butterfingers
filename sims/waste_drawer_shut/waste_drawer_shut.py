"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-05/Mon_Feb__5_15%3A12%3A42_2024/recordings/MP4/20252535.mp4 | 0–3.517 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Close the pull-out waste bin drawer in the modern kitchen. Recording: DROID TRI+52ca9b6a+2024-02-05-15h-12m-42s.

The arm lowers in front of the open dark-charcoal pull-out waste bin drawer (holding two white trash bins), closes its
jaws at 4.5-5.2 s, pushes the drawer smoothly shut by ~42 cm from 5.7 s to 12.0 s until flush under the white quartz
countertop, then opens its jaws and retracts clear through 14.8 s.
Measured: both calibrated room cameras (20252535, 25947356) give countertop height (TOP = 0.171 m), open drawer corners
(4.7 mm ray gap), and slide direction (+9.3 deg); refined against real frames with camera overlays.
Guesses: drawer mass (6.0 kg) and metal runner friction (slide('runner')), bin interior geometry, background room walls.
"""
from models.scenes.robot_views import arm, views
from engine.materials import slide

TOP = 0.171
CAB_AT = [0.704, -0.155, TOP]
CAB_YAW = 9.3

scene = dict(
    title='Close the pull-out waste bin drawer',
    task='waste_drawer_shut',
    exposure=-0.35,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    real={'cabinet/drawer': 0.42},
    objects=[
        dict(name='cabinet', model='waste_cabinet', at=CAB_AT, yaw=CAB_YAW,
             joints={'drawer': slide(6.0, 'runner', q0=0.42)}),
        dict(name='room', model='faucet_sink_room', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('waste_drawer_shut'),
)


def success(r):
    q0, q = r.angle('cabinet/drawer', 0), r.angle('cabinet/drawer')
    return dict(
        shut=q < 0.025,
        still=abs(q - r.angle('cabinet/drawer', -min(30, len(r.states)))) < 0.002,
        pushed_mm=1e3 * (q0 - q),
    )
