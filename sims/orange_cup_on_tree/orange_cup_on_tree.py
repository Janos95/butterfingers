"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-08-16/Wed_Aug_16_17%3A43%3A04_2023/recordings/MP4/25455306.mp4 | 0–7.05 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Hang the orange cup on the wooden mug tree. Recording: DROID PennPAL+acda9df3+2023-08-16-17h-43m-04s (30 s, a person teleoperates a Franka, CC-BY 4.0).

In the video: at 12.5 s the open jaws shut on the wall of the cup, opposite its ear, one finger inside; it is lifted and carried to the tree, its ear is threaded over the tip of the upper peg that
points to the arm (19 to 23 s), at 23.2 s it is let go, slides down the peg to the pole and hangs there swinging.

Measured. Both room cameras and the wrist camera in one fit to the table, the tree, the tape and the arm (mostly under 3 pixels, the room cameras up to 14 mm and 1.7 degrees off refit.json: the poses in
the .npz are these new ones). Cup by its rim, foot and ear in 14 pictures: 57 mm wide, 43 high, the ear an open ring 22 mm wide inside. Tree: pegs of 9 mm, their tips 90 mm from the pole's axis; peg_stand
is the same tree, with the sizes measured here. Table corner, wall, boxes on the wall, tape and the second arm by clicks in two cameras.
Guessed: the weights (cup 20 g, tree .45 kg, tape .17 kg), all friction as in the table; the second arm is a simple one of tubes, its cables, the toys and the room behind are only roughly right.
ready --physics: DOUBTFUL start 25/32 with the cup off by 5 mm and 4 deg.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0327, -.0731, .1411, -.00564, .98750, .15750, -.00266], 368.6, 0.   # the wrist camera, fitted with both room cameras to table, tree and tape
TOP = -.0598                                             # the table
TREE = .7020, -.0546
RISE, LONG = 22., .0967                                  # of the pegs: their rise and their length from the pole's axis
PAIRS = ((.3046, 20.9, RISE, LONG, RISE, LONG), (.2195, -69.1, RISE, LONG, RISE, LONG), (.1335, 20.9, RISE, LONG, RISE, LONG))
EAR = np.array([.0317, 0, .0255])                        # the middle of the cup's ear in the cup's frame; the ear is a ring round its y axis, 21 mm wide inside

scene = dict(
    title='Hang the orange cup on the wooden mug tree', task='orange_cup_on_tree', exposure=1.,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0026, full=True, points=.005))),
    objects=[
        dict(name='cup', model=('ear_cup', dict(height=.0435)), at=[.4564, -.0603, TOP+.0003], yaw=-101., **loose('plastic', .020)),
        dict(name='tree', model=('peg_stand', dict(r=.0807, height=.3465, pairs=PAIRS)), at=[*TREE, TOP+.0003], **loose('wood', .45)),
        dict(name='tape', model='tape_ring', at=[.5337, -.1602, TOP+.0003], **loose('paper', .17)),
        dict(name='room', model='white_lab_corner', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.72, 4))), at=[0, 0, 0]),
    ],
    views=views('orange_cup_on_tree'),
)


def threaded(cup, tree):
    """Name of the peg that goes through the cup's ear, or None. cup, tree: rotation and place."""
    for i, (z, az, up1, l1, up2, l2) in enumerate(PAIRS):
        for j, (a, up, l) in enumerate(((az, up1, l1), (az+180, up2, l2))):
            a, up = np.radians(a), np.radians(up)
            d = np.array([np.cos(a)*np.cos(up), np.sin(a)*np.cos(up), np.sin(up)])
            p, q = (cup[0].T @ (tree[0] @ (np.array([0, 0, z])+k*d)+tree[1]-cup[1])-EAR for k in (.012, l))
            if p[1]*q[1] < 0 and np.linalg.norm(p+(q-p)*p[1]/(p[1]-q[1])) < .0107:
                return f'{i}{j}'


def success(r):
    cup, tree = r.frame('cup'), r.frame('tree')
    p = r.points('cup')
    return dict(on_a_peg=threaded(cup, tree) is not None, hangs=p[:, 2].min() > TOP+.05, calm=r.speed('cup') < .35, tree_stands=r.tilt('tree') < 30 and abs(tree[1][2]-TOP) < .06,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, not_thrown=r.falls('cup') < 1.2, low_mm=1e3*(p[:, 2].min()-TOP), speed=r.speed('cup'))
