"""Source: https://huggingface.co/datasets/TacVerse/xtac-umi-g1-insert-divider (dataset) | 50.4–56 s | Licence: CC BY-SA 4.0

Slide the clear cross piece into the slots of both long dividers, in the middle column of a sorting box. TacVerse XTac-UMI-G1 insert-divider, episode 230, 50.4 to 56 s (CC BY-SA 4.0, share alike).

The piece ends in a small T on both sides. Each T belongs into a slot in the hub that every long divider has at half depth; the slot is open only at the top and narrower than
the T, so both ends must enter at once, from above, straight. Beside the hubs the piece also goes down to the floor of the box and stands there, 5 mm off, held by nothing. Everything is clear plastic, the box is light and slides.

Measured with the head's two cameras (the distance of the eyes from the recorded places of the hands, +-6 %): rim 222 x 149, columns 74 to 76, pieces at half depth, box about 48 high. From the wrist picture: T 4 wide, hub 8 to 9.
From the recorded hand: held in the middle, fingers 33 degrees off the vertical, start 17 cm above and 9 cm in front. An earlier preparation (xtac_clear_divider) had a piece across all three columns; the film shows this one.
Guesses: thickness of the piece (1.5), play in the slots (.3 on every side), depth of the T (1.3), heights inside, weights, friction.
Tried: .3 mm off to any side, 1 degree turned or leaning pass; .8 mm off and 5 degrees turned stay on top of the hubs; 8.5 and 20 mm beside the piece stands on the floor and looks right.
STAND-IN: piece and dividers are stiff (a piece of 73 x 42 x 1.5 mm bends by .1 mm under a newton at its end); dividers and lid are fixed to the box.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
SIMS = Path(__file__).parent

FLOOR, HIGH, TILT, OVER = .002, .042, 33., .0365           # box floor, height of the piece, lean of the fingers, the hand's middle above the piece's lower edge
try:
    hand = np.load(SIMS/'cross_piece_in_box.npz')['initial_hand'].astype(float)
except FileNotFoundError:
    hand = np.r_[0, -.09, .22, 0, 0, 0, 1]
R = quat_mat(hand[3:7]); c, s = np.cos(np.radians(TILT)), np.sin(np.radians(TILT))
SEAT = np.column_stack([[0, 1., 0], [-c, 0, s], [s, 0, c]])  # the hand when the piece is home: jaws along y, fingers down and to the left
B = R@SEAT.T
low = hand[:3]-OVER*B[:, 2]

scene = dict(
    title='Slide the clear cross piece into the slots of the two long dividers in the middle column of the sorting box, so that both its ends sit in their slots and it stands on the bottom of the box, and let go of it',
    task='cross_piece_in_box', exposure=.5, holding=.0015, clearance=.3,
    objects=[
        dict(name='piece', model='clear_cross', at=low.tolist(), quat=mat_quat(B).tolist(), **loose('plastic', .006)),
        dict(name='box', model='shape_sorter_box', at=[0, 0, .0001], **loose('plastic', .23)),
        dict(name='table', model=('stool_plain_table', dict(size=(1.0, .9), top=(.86, .87, .88))), at=[0, .10, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.28, -.27, .36), target=(0, 0, .03), fov=45), dict(eye=(.02, -.16, .30), target=(0, 0, .03), fov=35)],
)


def success(r):
    (A, a), (C, b) = r.frame('piece', -1), r.frame('box', -1); q, M = C.T@(a-b), C.T@A
    turn = np.degrees(np.arctan2(M[1, 0], M[0, 0])); turn = (turn+90) % 180-90
    # in both slots it has .3 mm of room; beside a hub its middle is 2 mm off at least (one end) or 6 (both)
    return dict(in_the_slots=bool(abs(q[0]) < .001 and abs(q[1]) < .0008 and abs(turn) < 1.), on_the_bottom=bool(abs(q[2]-FLOOR) < .001 and M[2, 2] > np.cos(np.radians(1.5))), still=r.speed('piece') < .03, box_stands=r.tilt('box') < 3,
                released=np.linalg.norm(r.points('piece', 'hand'), axis=1).min() > .01, along_mm=1e3*q[0], off_mm=1e3*q[1], high_mm=1e3*(q[2]-FLOOR), turned=turn)
