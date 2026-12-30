"""Source: https://archive.org/details/gov.ntis.ava20905vnb1 | 39.40–40.46 s | Licence: Public Domain

Lift the orange rescue case by the handle and hold it clear in front of the shelf.
Food and Drug Administration, Hidden Danger: Oxygen Regulator Fires (2000),
AVA20905VNB1. Just the lift, before the firefighter turns to carry it away.

Estimated from the front view: the case spans about 285 pixels by 105, with
a handle opening about 60 pixels wide. Assuming a 12 cm opening gives roughly
54 by 20 cm, with depth estimated from the turn. The bottom rises by about
40 pixels. Allow 5 cm of clearance above the shelf and require the back edge
to clear its lip. Depth travel is uncertain in this view.
The closed case and contents are one rigid load (estimated 2.65 kg, plastic
exterior). The truck bay is reduced to its open shelf on a worktable. The
scripted arm takes longer than the hand and pauses to show the final grip.
"""
import numpy as np

from engine.materials import loose
from engine.success import between
from tools.run import path

scene = dict(
    title='Lift the orange rescue case by the handle and hold it clear in front of the shelf',
    task='lift_rescue_case',
    objects=[
        dict(name='case', model='rescue_case', at=[0, .45, .0703], **loose('plastic', 2.65)),
        dict(name='shelf', model='rescue_shelf', at=[0, .31, 0]),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.26, -.77, .49), target=(0, .32, .21), fov=51),
           dict(eye=(.86, -.05, .49), target=(0, .32, .20), fov=57)],
)


def demo():
    down = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    grip = (0, .45, .253)
    return path([
        (0, (-.14, .31, .42), down, .074),
        (.8, (0, .45, .35), down, .074),
        (1.35, grip, down, .074),
        (1.75, grip, down, .022),
        (2.05, grip, down, .022),
        (2.64, (0, .43, .343), down, .022),
        (3.82, (0, .155, .343), down, .022),
        (4.45, (0, .155, .343), down, .022),
    ])


def success(r):
    p = r.points('case', 'shelf')
    hand = r.local(r.frame('hand')[1], 'case')
    at_handle = abs(hand[0]) < .061 and abs(hand[1]) < .022 and abs(hand[2]-.189) < .025
    return dict(lifted=p[:, 2].min() > .070+.050, in_front=p[:, 1].max() < 0,
                held=at_handle and between(r, 'case', r.states[-1]), steady=r.speed('case', last=.3) < .05,
                clearance_m=p[:, 2].min()-.070, back_edge_m=p[:, 1].max())
