"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-23/Tue_May_23_19%3A11%3A57_2023/recordings/MP4/23897859.mp4 | 0–4.07 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the yellow toy tape measure out of an open tool case by its crank knob and put it on the table. Recording: DROID ILIAD+7ae1bcff+2023-05-23-19h-11m-57s (17.5 s; a person teleoperates a Franka, CC-BY 4.0).

0.0  oak table in a lab: a white carton, on it an open black tool case with a white tray; in the tray a yellow and a red toy tape measure, a nut driver, a bolt
9.0  the hand comes down over the yellow one and closes at 10.0 on the black crank knob on its disc, 10 mm wide and 11 mm high
10.6  lifts it by the knob out of its pocket, carries it past the orange cup over the carton's edge and down
16.2  sets it on the table beside the carton, opens, stays there. It lies at (.433, .143), in the video at (.441, .146)
Measured: cameras fitted to the arm's outline in the next recording (19h-12m-25s, 28 s later, same cameras), within 2 mm at the grip here; the yellow one's outline from straight above, its disc in 15 wrist
pictures (it leans 12 degrees towards the arm, both room cameras say the same), height and place of the knob by rays from both room cameras (the tape was moved 4.5 mm along y for that after the first checks: the knob had sat at the pads' edge); carton, case, red one, table by clicks; table's height from grain matched between wrist pictures.
Guessed: weights (70 g, red one 55 g), the shape of the pockets: their floors lean as the two things do, the walls open upwards; the clear lid is drawn milky; everything behind the table."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose
from engine.success import settled

TOP = -.1301                                              # the table
# where the two tape measures lie in the tray: middle of the bottom, quaternion (they lean 12 degrees; RED and YELLOW in models/toy_tools.py)
YELLOW, RED = ([0.56542, -0.02932, 0.12329], [-0.02184, -0.10301, 0.44915, 0.88723]), ([0.60956, -0.10144, 0.13609], [-0.07085, 0.07886, 0.04337, 0.99342])


scene = dict(
    title='Take the yellow toy tape measure out of the open tool case and put it on the table', task='tape_measure_out', exposure=2.0,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0088, full=True, points=.005))),
    objects=[
        dict(name='tape', model='crank_tape_measure', at=[*YELLOW[0][:2], TOP+YELLOW[0][2]], quat=YELLOW[1], **loose('plastic', .070)),
        dict(name='red_tape', model='toy_tape_measure', at=[*RED[0][:2], TOP+RED[0][2]], quat=RED[1], **loose('plastic', .055)),
        dict(name='case', model='toy_case_on_carton', at=[0, 0, TOP]),
        dict(name='things', model='butcher_things', at=[0, 0, TOP]),
        dict(name='table', model='butcher_table', at=[0, 0, TOP]),
        dict(name='hall', model='dark_hall', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.89)), at=[0, 0, 0], quat=mat_quat(base('tape_measure_out')[0]).tolist()),
    ],
    views=views('tape_measure_out'),
)


def success(r):
    p, red = r.points('tape'), r.track('red_tape')
    return dict(on_table=-.003 < p[:, 2].min()-TOP < .004, by_itself=settled(r, 'tape'), red_stays=np.linalg.norm(red[-1]-red[0]) < .06, put_down=r.falls('tape') < 1., still=r.speed('tape') < .03,
                hand_off=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03)
