"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-03/Wed_Jan__3_14%3A35%3A06_2024/recordings/MP4/20252535.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Remove the yellow can from the wooden bowl and put it on the table.
Recording: DROID TRI+52ca9b6a+2024-01-03-14h-35m-06s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

On the narrow matte-black kitchen table beside the white gas stove in the TRI small house, a slim yellow-and-black
aluminum beverage can (57 mm dia x 146 mm tall) stands upright inside a large flared wooden salad bowl. The arm
descends into the wooden bowl, grasps the yellow can in one crisp grasp (4.8-11.5 s, measured jaw width 57 mm),
lifts it ~21 cm out of the bowl, carries it ~47 cm across the black table, sets it upright on the grey woven
placemat (11.0-11.5 s), releases cleanly, and retracts clear by 12.7 s.

Measured from both calibrated room cameras (1 px arm fit): black table TOP=-0.020, wooden salad bowl (28.4 cm rim
dia x 11.8 cm tall, bottom 13 mm thick) at [0.635, -0.352, TOP], yellow can starts inside bowl at
[0.622, -0.354, TOP + 0.0134] (its rim in both room cameras; the hand grasps at [0.616, -0.354]), ends upright on placemat at
[0.602, +0.121, TOP + 0.0025].
The can was 158 mm tall until 24 December. Its outline in both room cameras gives 146 to 150 mm, its rim in the bowl stands at .140 (now .139, before .151):
146 mm, the size such cans are made in.
Guesses: weights (yellow can 0.18 kg, wooden bowl 0.45 kg, black mug 0.35 kg), room walls.
DOUBTFUL can_out_of_bowl: width 5.0-11.5 s: jaws 50.9 mm apart, recorded 56.7 (they hold the can on the shoulder under its rim).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -.020
BOWL_XY = (.635, -.352)
CAN_XY = (.622, -.354)
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.057, full=True, points=.005)))

scene = dict(
    title='Remove the yellow can from the wooden bowl and stand it on the table',
    task='can_out_of_bowl',
    exposure=.5,
    arm=HAND,
    objects=[
        dict(name='can', model=('microwave_yellow_can', dict(height=.146)), at=[*CAN_XY, TABLE + .0134], yaw=20., **loose('metal', .18)),
        dict(name='wood_bowl', model='wood_bowl', at=[*BOWL_XY, TABLE + .0002], **loose('wood', .45)),
        dict(name='mug', model='microwave_black_mug', at=[.475, -.145, TABLE + .0002], yaw=120., **loose('glaze', .35)),
        dict(name='placemat', model='placemat', at=[.585, .155, TABLE + .0001], yaw=-8.),
        dict(name='table', model='narrow_black_table', at=[.575, -.050, TABLE], yaw=-6.),
        dict(name='stand', model=('robot_stand', dict(ground=-.76)), at=[0, 0, 0]),
        dict(name='room', model='microwave_table_room', at=[0., 0., 0.]),
    ],
    views=views('can_out_of_bowl'),
)


def success(r):
    c = r.points('can')
    b = r.points('wood_bowl')
    cc, bc = c.mean(0), b.mean(0)
    apart = float(np.hypot(*(cc[:2] - bc[:2])))
    hand = float(np.linalg.norm(c - r.frame('hand')[1], axis=1).min())
    return dict(
        put_down=r.falls('can') < 1.,
        out_of_bowl=apart > .18,
        on_table=-.004 < float(c[:, 2].min()) - TABLE < .010,
        upright=r.tilt('can') < 12,
        bowl_stays=r.tilt('wood_bowl') < 30,
        hand_clear=hand > .04,
        still=r.speed('can') < .03,
        apart_mm=1e3 * apart,
    )
