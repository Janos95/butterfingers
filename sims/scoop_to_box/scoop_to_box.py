"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-17/Wed_Jan_17_14%3A38%3A38_2024/recordings/MP4/20252535.mp4 | 0–2.533 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the blue measuring scoop from the yellow bowl and place it into the wooden box.
Recording: DROID TRI+52ca9b6a+2024-01-17-14h-38m-38s (CC-BY 4.0).
Earlier engine: the recorded hand is 2.09 mm in the scoop for .16 s (limit 2), the Franka .46 mm; it stays a test task, since only the Franka plays there.

In the same round-table lounge scene as spice_upright, the gripper descends onto the rim of the cyan measuring scoop
resting atop the colorful cereal heap in the yellow bowl at 5.2-6.2 s (measured rim width 5.3 mm), lifts it cleanly out,
carries it 36 cm into the open pale-wood box, and releases it at 10.0-10.7 s.

Measured: droid at on room1/room2 (2.5-6.9 mm ray miss) gives scoop cup (0.654, 0.067, 0.179), handle tip (0.760, 0.035, 0.185),
yellow bowl (0.635, 0.120, 0.110), wooden box (0.675, -0.245, 0.110), table top z=0.110 m.
Physics: loose('plastic', 0.035) from engine/materials.py; 5.2 mm cup rim wall matching 5.3 mm measured grip.
Guesses: scoop weight (35 g) and rigid cereal mound geometry inside the yellow bowl.
"""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose

TOP = 0.110
BOX_AT = (0.675, -0.245)
EXTRAS = (('blue_bowl', 0.82, 0.16), ('cup', 0.72, 0.25), ('napkin', 0.50, 0.22))

scene = dict(
    title='Move the blue scoop from the yellow bowl into the wooden box',
    task='scoop_to_box',
    arm=dict(arm(wrist=TRI), hand=('robotiq_hand', dict(grip=0.0053, full=True, points=0.005))),
    objects=[
        dict(name='room', model=('round_lounge_room', dict(top_z=TOP, extras=EXTRAS)), at=[0, 0, 0]),
        dict(name='bowl', model='yellow_cereal_bowl', at=[0.625, 0.109, TOP + 0.0002]),
        dict(name='box', model='wood_box', at=[*BOX_AT, TOP + 0.0002], yaw=18.),
        dict(name='scoop', model='ironing_blue_scoop', at=[0.642, 0.070, TOP + 0.032], yaw=-20., **loose('plastic', 0.035)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('scoop_to_box'),
    then=dict(seconds=1.0, move=[0, 0, 0.05]),
)


def success(r):
    pts = r.points('scoop')
    c = r.frame('scoop')[1]
    d_box = float(np.linalg.norm(c[:2] - np.array(BOX_AT)))
    return dict(
        in_box=d_box < 0.085 and TOP + 0.004 < float(pts[:, 2].min()) < TOP + 0.050,
        out_of_bowl=float(np.linalg.norm(c[:2] - np.array([0.635, 0.120]))) > 0.18,
        still=r.speed('scoop', last=0.3) < 0.05,
        released=r.distance('hand', 'scoop') > 0.04,
        box_dist_mm=1e3 * d_box,
    )
