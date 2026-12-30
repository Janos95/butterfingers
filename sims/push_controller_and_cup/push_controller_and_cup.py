"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-16/Sat_Dec_16_00%3A12%3A25_2023/recordings/MP4/23804457.mp4 | 0–5.533 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the game controller to the left and the red cup forward on the wooden table.
Recording: DROID WEIRD+f1c42455+2023-12-16-00h-12m-25s (CC-BY 4.0).

The arm starts above the light maple butcher-block workbench with jaws open (85 mm).
After an initial reach, with jaws open (85 mm), it pushes the bright red wide soup mug forward (+x, away from the robot) by ~13 cm (14.5 to 17.0 s),
then sweeps behind the blue-and-black game controller and pushes it to the left (+y, toward the red plate) by ~15 cm (17.0 to 23.0 s).

Measured: both calibrated room cameras (23804457 and 28834630, <= 1 px fit on arm) triangulate the tabletop height (z=0.198 m),
table yaw (-17.5 deg), red plate (round: [0.589, 0.345], r=0.148 m), red cup start ([0.489, -0.125]) and end (round: [0.624, -0.147], r=0.081 m),
game controller start ([0.545, 0.055]) and end (~[0.618, 0.245]), white cup ([0.702, 0.006]), and green bowl ([0.463, -0.259]).
Physics: all loose bodies use loose() from engine/materials.py (plastic for controller, red cup, plate, white cup, bowl).
Guesses: masses, exact thumbstick profile of controller.
Not modeled: clear water bottle, white box, blue towel on far right.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW = .205, -17.5
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0, full=True, points=.005)))

scene = dict(
    title='Push the game controller to the right and the red cup away from the robot',
    task='push_controller_and_cup',
    exposure=.35,
    arm=HAND,
    real={'controller': 0.0, 'red_cup': 0.0},
    then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='controller', model='blue_game_pad', at=[.540, .052, TOP + .0002], yaw=28., **loose('plastic', .21)),
        dict(name='red_cup', model='wicker_red_cup', at=[.496, -.136, TOP + .0002], yaw=15., **loose('plastic', .18)),
        dict(name='red_plate', model='wicker_red_plate', at=[.589, .345, TOP + .0002], **loose('plastic', .22)),
        dict(name='white_cup', model='tall_white_cup', at=[.702, .006, TOP + .0002], **loose('plastic', .14)),
        dict(name='bowl', model='wicker_small_bowl', at=[.463, -.268, TOP + .0002], **loose('plastic', .12)),
        dict(name='table', model=('maple_wood_table', dict(depth=.58, y0=-1.60, y1=1.20, ground=-.92)), at=[.265, .150, TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('push_controller_and_cup'),
)


def success(r):
    cp, rp = r.points('controller'), r.points('red_cup')
    ct, rt = r.track('controller'), r.track('red_cup')
    right, depth = np.array([[-.2314, .9729], [.9729, .2314]]) @ (ct[-1]-ct[0])[:2]  # outside view
    # Red cup pushed forward (+x in robot frame, away from the robot) by > 5 cm
    ctrl_dy = float(ct[-1][1] - ct[0][1])
    cup_dx = float(rt[-1][0] - rt[0][0])
    rp_p = r.points('red_plate')
    return dict(
        controller_right=right > .05 and right > .5*np.hypot(right, depth),
        cup_forward=cup_dx > .05,
        both_on_table=-.005 < cp[:, 2].min() - TOP < .012 and -.005 < rp[:, 2].min() - TOP < .012,
        both_upright=r.tilt('controller') < 30 and r.tilt('red_cup') < 30,
        still=max(r.speed('controller'), r.speed('red_cup')) < .03,
        plate_on_table=-.005 < rp_p[:, 2].min() - TOP < .012 and r.tilt('red_plate') < 15,
        others_stay=all(np.linalg.norm(r.track(n)[-1] - r.track(n)[0]) < .06 and r.tilt(n) < 30 for n in ('white_cup', 'bowl')),
        ctrl_dy_cm=100. * ctrl_dy, right_cm=100*right, depth_cm=100*depth,
        cup_dx_cm=100. * cup_dx,
    )

# THINGS: ('blue_game_pad', 'blue game controller', ('o',), None)
# THINGS: ('wicker_red_cup', 'red cup', ('k', 'o'), 'in')
# THINGS: ('wicker_red_plate', 'red plate', ('k',), 'on')
# THINGS: ('tall_white_cup', 'white cup', ('k', 'o'), 'in')
# THINGS: ('wicker_small_bowl', 'green bowl', ('k',), 'in')
