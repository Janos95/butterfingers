"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_13%3A46%3A47_2023/recordings/MP4/29431508.mp4 | 0–5.583 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the grey game controller out of a dish by its bridge, carry it off flat and lay it on the table, face down as it was.
Recording: DROID TRI+52ca9b6a+2023-11-02-13h-46m-47s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

In the video: 13.4 to 14.5 s the open jaws come down over the controller, one pad tips it by up to 19 degrees; 14.9 s the jaws shut across its bridge; 16 to 21.5 s it is carried;
21.6 to 22 s it is let go about 1.5 cm above the table.

Measured. The controller by its eight screws in the wrist picture at some 25 moments and by one room camera, all in one fit with the finger pins (the wrist's eye stands 1.6 to 2.5
degrees off the usual place that day). The bridge is built 49 mm across; the jaws read 53. The table lies 69 mm below the arm's foot by the cupboard's corner in both room cameras, the
feet of dish and cup and the table's known size; two weak marks in the wrist picture said 80 to 86. The whole room is that of the day before (models/whiteboard_office.py), 47 mm lower and
shifted. The dishes, glass, cup, bowls and sponge by their rims and outlines.

Moved for the replay, within the error of measuring: the controller by 8 mm in x and 2 degrees. Farther out the jaw meets its edge and carries it tilted by 40 degrees (that passes too).
Guessed: all weights; the place of the thumb sticks and the centre of mass, chosen so that the controller rights itself on the table as in the video (a hidden block stands for battery
and board). No friction is tuned.
`ready --physics` DOUBTFUL: 15.0 to 21.7 s the jaws are 48.9 mm apart, recorded 44.6: the bridge is built by the screws, not by the jaws. Rolled off the dish's edge or dropped it does not count (put_down).
Simple: the glass is drawn pale and solid; dish and cup are one body, so are the two grey bowls; cable, mug and blue bowl are fixed; the basket on the cart and the
bottles are missing.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, DROP = -.0690, .0474                                # the table; it and the room lie so much lower under the arm than the day before (whiteboard_office.py)
X, Y, YAW = .3555, -.1463, 91.                           # the controller
DISH = .3729, -.1595

scene = dict(
    title='Take the grey game controller out of the dish and put it flat on the table', task='controller_out_of_dish', exposure=.70,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0490, full=True, points=.005))),
    objects=[
        dict(name='controller', model='grey_game_pad', at=[X, Y, TOP+.0066], yaw=YAW, **loose('plastic', .190)),
        dict(name='dish', model='sand_dish', at=[*DISH, TOP+.0002], **loose('plastic', .190)),
        dict(name='steel_cup', model='dish_and_cup', at=[.712, -.021, TOP+.0002], **loose('plastic', .270)),
        dict(name='sponge', model='peanut_sponge', at=[.540, -.335, TOP+.0002], yaw=-54., **loose('foam', .045)),
        dict(name='glass', model='tall_glass', at=[.442, .033, TOP+.0002], **loose('glass', .32)),
        dict(name='grey_bowls', model='bowls_askew', at=[.4031, .2078, TOP+.0002], **loose('plastic', .220)),
        dict(name='blue_bowl', model='blue_on_sand', at=[.780, -.220, TOP+.0002]),
        dict(name='cable', model='coiled_cable', at=[.378, .058, TOP+.0002], yaw=-12.),
        dict(name='mug', model='red_mug_and_tape', at=[.352, .945, TOP+.0002]),
        dict(name='table', model=('white_office_table', dict(bean=False)), at=[-.080, -.175, -DROP]),
        dict(name='cupboard', model='pine_cupboard', at=[-.1085, -.170, -DROP]),
        dict(name='chair', model='red_chair', at=[.640, -.700, -DROP]),
        dict(name='room', model=('board_office', dict(cams=False)), at=[-.080, -.175, -DROP]),
        dict(name='cams', model='office_cams', at=[0, 0, -DROP]),
        dict(name='stand', model=('robot_stand', dict(ground=round(-.760-DROP, 4))), at=[0, 0, 0]),
    ],
    views=views('controller_out_of_dish'),
)


def success(r):
    p, d = r.points('controller'), r.frame('dish')[1]
    c = r.frame('controller')[1]
    low = p[:, 2].min()-TOP
    away = np.hypot(*(p-d)[:, :2].T).min()               # its nearest point from the dish's middle; the dish reaches .106
    hand = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    return dict(on_the_table=abs(low) < .004 and r.tilt('controller') < 8, out_of_the_dish=away > .106, still=r.speed('controller') < .03, dish_stands=r.tilt('dish') < 30 and abs(d[2]-TOP) < .06, put_down=r.falls('controller') < 1., released=hand > .03,
                falls=r.falls('controller'), hand_mm=1e3*hand, x_mm=1e3*c[0], y_mm=1e3*c[1], dish_x=1e3*d[0], dish_y=1e3*d[1])
