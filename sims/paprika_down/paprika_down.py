"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-12-18/Mon_Dec_18_22%3A32%3A07_2023/recordings/MP4/27432424.mp4 | 0–6.033 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a tin of paprika from the top board of a shelf and stand it on the board below, between the jars. Recording: DROID IPRL+edf28ef3+2023-12-18-22h-32m-07s (a person teleoperates a Franka, CC-BY 4.0).

In the video the jaws close on the tin's broad sides at about 14.5 s, bring it out in front of the shelf, reach in over the lower
board and let the tin go at 23 s. Measured: the boards in both room cameras (2 to 3 pixels), the tin's place and size (1 pixel; 61.5 mm broad, and the jaws read
68 mm because they hold it crooked), the jars, the avocado and the tomatoes as cylinders and lumps (1 to 5 pixels, in three cameras), and where the tin ends. The recorded arm leans
2 degrees, which the path takes into account.
Guessed: all weights (tin 130 g), the two narrow bottles behind the tub (little of them is seen), floor, wall, hall, and the shelf below the two boards that are used.
Simplified: things the hand comes nowhere near are fixed to the shelf (one simulated world takes six loose things here), drinking glasses are solid, prints are not
the brands' pictures, and the tote bag is left out."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, BOARD, LOW, FLOOR = .671, .323, -.028, -.92         # tops of the boards, above the arm's base
SHELF, YAW = (.7706, .0184), 2.6
GOAL = .6763, .1057                                      # where it stands in the end in the video

scene = dict(
    title='Take the tin of smoked paprika from the top shelf and stand it on the shelf below', task='paprika_down', exposure=1.1, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.068, full=True, points=.005))),
    objects=[
        dict(name='tin', model='spice_tin', at=[.6513, .1022, TOP+.0002], yaw=-6.5, **loose('metal', .13)),
        dict(name='avocado', model='avocado', at=[.6861, .1872, TOP+.0002], yaw=82, **loose('skin', .20)),
        dict(name='tomato', model='flask_tomato', at=[.7078, .0003, TOP+.0002], **loose('skin', .12)),
        dict(name='tomato_2', model='flask_tomato', at=[.735, -.060, TOP+.0002], yaw=70),
        dict(name='noodles', model='noodle_bag', at=[.760, -.185, TOP+.0002], yaw=15),
        dict(name='barbecue', model='clear_spice_jar', at=[.7038, .2055, BOARD+.0002], **loose('plastic', .16)),
        dict(name='pepper', model=('clear_spice_jar', dict(r=.0284, height=.1462, cap=(.75, .08, .05), body=(.52, .46, .16), label=(.66, .62, .20))), at=[.7987, .1919, BOARD+.0002]),
        dict(name='powder', model='paper_can', at=[.6911, -.0412, BOARD+.0002], yaw=160, **loose('paper', .25)),
        dict(name='herbs', model=('clear_spice_jar', dict(r=.0250, height=.1222, body=(.10, .08, .06), label=(.05, .05, .05))), at=[.7680, -.0338, BOARD+.0002], **loose('plastic', .14)),
        dict(name='thyme', model=('clear_spice_jar', dict(r=.0255, height=.1128, body=(.25, .23, .19), label=(.30, .28, .24), upper=.075)), at=[.8292, .1092, BOARD+.0002]),
        dict(name='chili', model=('clear_spice_jar', dict(r=.0182, height=.1270, cap=(.75, .08, .05), body=(.30, .04, .03), label=(.34, .05, .04))), at=[.7649, -.0778, BOARD+.0002]),
        dict(name='extract', model=('clear_spice_jar', dict(r=.0142, height=.1371, cap=(.86, .86, .85), body=(.20, .10, .04), label=(.24, .13, .06))), at=[.8119, -.0744, BOARD+.0002]),
        dict(name='tub', model=('paper_can', dict(r=.0502, height=.142, tub=True)), at=[.7100, -.131, BOARD+.0002], yaw=150),
        dict(name='syrup', model=('clear_spice_jar', dict(r=.0236, height=.1455, cap=(.86, .86, .85), body=(.16, .05, .03), label=(.14, .05, .03))), at=[.7868, -.167, BOARD+.0002]),
        dict(name='bottle', model='drink_bottle', at=[.7113, .1138, LOW+.0002]),
        dict(name='shaker', model=('drink_bottle', dict(grey=True)), at=[.749, .218, LOW+.0002], yaw=-60),
        dict(name='shelf', model='food_shelf', at=[*SHELF, 0], yaw=YAW),
        dict(name='room', model='round_hall', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=FLOOR)), at=[0, 0, 0]),
    ],
    views=views('paprika_down'),
)


def success(r):
    tin, stood = r.frame('tin')[1], [r.track(n) for n in ('barbecue', 'powder', 'herbs', 'avocado', 'tomato')]
    a = np.radians(YAW)
    d = np.subtract(tin[:2], SHELF)
    x, y = np.cos(a)*d[0]+np.sin(a)*d[1], -np.sin(a)*d[0]+np.cos(a)*d[1]                                 # in the shelf's own axes
    return dict(on_lower_board=abs(tin[2]-BOARD) < .004 and abs(x) < .128 and abs(y) < .278, upright=r.tilt('tin') < 4, put_down=r.falls('tin') < 1., still=r.speed('tin') < .02,
                released=np.linalg.norm(r.points('tin')-r.frame('hand')[1], axis=1).min() > .04, others_stay=max(np.linalg.norm(t[-1]-t[0]) for t in stood) < .06,
                off_mm=1e3*np.hypot(*np.subtract(tin[:2], GOAL)), others_mm=1e3*max(np.linalg.norm(t[-1]-t[0]) for t in stood))
