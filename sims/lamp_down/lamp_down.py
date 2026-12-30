"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0244/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8850.920,8860.880 | 8850.920–8860.880 s | Licence: CC BY 4.0

Place the desk lamp on the computer desk. Recording: hifi3_place_the_desk_lamp_on_the_computer_desk, left hand.

The hand holds the black lamp by its stem, which lies deep between the closed fingers. It carries the lamp to the desk, rests it there from 5 s, opens at
6 s and draws back. The lamp's shape and the desk's height were fitted to the wrist video after the release; the recorded path does not agree
with that video better than 1-2 cm, so the furniture may be off by as much. In the video the held stem lies up to 3 cm deeper in the hand and the lamp's
head crosses the picture from left to right; here the hand's housing is in the way, so the head stands steeper and hides more of the wrist view. The cord, tied in loops on
the stem, is one stiff piece with the lamp and sits behind the stem, where stiff loops leave room for the fingers.
"""
from math import cos, radians, sin

import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

YAW, REST, LEAN = 3.3, 560, .008                         # turn of the lamp on the desk; the tick at which it rests there; how far the stem's top leans
GRIP, DEEP = .199, .042                                  # height of the fingers' middle on the stem; how far behind the pads the stem lies
goals = np.load(SIMS/'lamp_down/lamp_down.npz')['source_goals'][:, 0]
R0, R1 = quat_mat(goals[0, 3:7]), quat_mat(goals[REST, 3:7])
a = radians(YAW)
stand = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
v = R1.T @ stand @ np.array([LEAN/.262, 0, 1])           # the stem in the hand; the jaws turn it into their own middle plane
b = np.arctan2(v[0], v[1])
fix = np.array([[cos(b), -sin(b), 0], [sin(b), cos(b), 0], [0, 0, 1]])
turn = R0 @ fix @ R1.T @ stand
spot = goals[0, :3]+R0 @ [0, 0, DEEP]-turn @ [LEAN*GRIP/.262, 0, GRIP]
HUTCH = 6.                                               # seen from above the foot stands parallel to the hutch, 3 cm before it, at its right partition
c = radians(HUTCH)
foot = goals[REST, :3]+R1 @ [0, 0, DEEP]+.089*stand[:, 0]
FRONT = foot[0]-.312*cos(c)-.080*sin(c), foot[1]-.312*sin(c)+.080*cos(c)


def at(x, y, z=0.):
    """A place given in the frame of the hutch, z above the desk."""
    return [FRONT[0]+x*cos(c)-y*sin(c), FRONT[1]+x*sin(c)+y*cos(c), z]


scene = dict(
    title='Place the desk lamp on the desk', task='hifi3_place_the_desk_lamp_on_the_computer_desk', exposure=1.15, holding=.0076,
    objects=[
        dict(name='lamp', model=('visor_lamp', dict(lean=LEAN)), at=spot.tolist(), quat=mat_quat(turn).tolist(), mass=.75, friction=.5),
        dict(name='hutch', model=('ledge_hutch', dict(depth=.20, widths=(.300, .304, .235), tall=.420, shelves=(-.203, -.203, -.263), lined=True)), at=at(0, 0, .4202), yaw=HUTCH),
        dict(name='bowl', model='tea_mug', at=at(.09, .09, .2175), yaw=HUTCH-60),
        dict(name='mug', model='tea_mug', at=at(.225, .09, .2175), yaw=HUTCH-90),
        dict(name='flowers', model='potted_plant', at=at(.545, -.110, .0003)),
        dict(name='room', model=('storage_hall', dict(x0=-1.6, x1=2.6, y0=-2.8, y1=0., floor='concrete')), at=at(0, .2025, 0), yaw=HUTCH),
    ],
    views=[dict(eye=(.62, -.42, .50), target=(-.02, .24, .12), fov=54), dict(eye=(-.62, -.25, .36), target=(.0, .24, .14), fov=52)],
)


def success(r):
    p = r.points('lamp')
    return dict(set_down=r.falls('lamp') < 1.3, on_desk=abs(p[:, 2].min()) < .003, upright=r.tilt('lamp') < 2, still=r.speed('lamp') < .02, moved=np.linalg.norm(r.frame('lamp')[1]-r.frame('lamp', 0)[1]) > .25,
                released=r.points('lamp', 'hand')[:, 2].max() < -.02)
