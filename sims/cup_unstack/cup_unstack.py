"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-05-31/Wed_May_31_10%3A49%3A04_2023/recordings/MP4/20521388.mp4 | 0–2.14 s (57 fps video, 3.8× the robot’s speed) | Licence: CC BY 4.0

Take the wooden egg cup off a tower of toy blocks and stand it on the desk. Recording: DROID RAIL+ah6fcd56+2023-05-31-10h-49m-04s (a person teleoperates a Franka, CC-BY 4.0).

The egg cup stands on a column, the column on an arched block, all three loose. The jaws close on the cup's bowl, lift it off, carry it 10 cm aside and 12 cm down, set it on the desk and open;
going up, a finger pushes the cup 1 cm further, in the video as in the replay. At the end it stands 13 mm from where the real one does. The recording ends .9 s after the jaws open and .3 s after
that push, so the cup may still rock a little then: the rule asks for calm, not for still.
ready --physics: DOUBTFUL, start 26/32 with the cup + post + block off by 5 mm and 4 deg (a loose tower 15 cm tall on a 27 mm foot; at 3 mm 32 of 32, with the Franka too).
Measured: DROID's pose of the first room camera was 14 degrees off (the drawn hand lay beside the real one). Both room cameras were fitted again, with the fingertips in 6 frames and the outlines of tower,
cup and ball in all three cameras, to about 1 px; the corrected poses are in the .npz. Sizes and places of the cup, column, block and ball come from the same fit (heights to about 3 mm).
Guesses: weights (wood), wall and hollow of the cup, the room. The desk is that of rail.py, a little deeper, and what leans behind it is a plain board.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0730                                              # the desk's top
YAW = -50.0                                             # of the block
GOAL = np.array([.5503, .1156])                         # there the cup stands in the last frame

HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0465, full=True, points=.005)))

scene = dict(
    title='Take the wooden egg cup off the top of the tower and stand it on the desk', task='cup_unstack', exposure=.5, arm=HAND,
    objects=[
        dict(name='cup', model='egg_cup', at=[.5961, .0232, Z+.1194], **loose('wood', .018)),
        dict(name='post', model='wooden_post', at=[.5963, .0228, Z+.0277], **loose('wood', .037)),
        dict(name='block', model='arch_block', at=[.5929, .0162, Z+.0001], yaw=YAW, **loose('wood', .025)),
        dict(name='ball', model='ball_on_ring', at=[.6692, .1011, Z+.0001], **loose('wood', .024)),
        dict(name='desk', model=('walnut_desk', dict(size=(.435, .625), shelf=(.420, .535, .1400))), at=[.4500, -.3510, Z], yaw=4.2),
        dict(name='easel', model=('easel', dict(width=.615)), at=[.4410, -.0380, Z], yaw=4.2),
        dict(name='stand', model='rail_stand', at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('cup_unstack'),
)


def success(r):
    q, p = r.frame('cup')[1], r.frame('post')[1]
    return dict(on_the_desk=abs(q[2]-Z) < .004, upright=r.tilt('cup') < 5, beside=np.hypot(*(q-p)[:2]) > .05, tower_stands=abs(p[2]-Z-.0275) < .003 and r.tilt('post') < 5, put_down=r.falls('cup') < 1., calm=r.speed('cup', last=.1) < .15,
                let_go=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .02, goal_mm=1e3*np.hypot(*(q[:2]-GOAL)))
