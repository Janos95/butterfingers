"""Source: https://huggingface.co/datasets/lerobot/roboturk (dataset) | 0–12 s | Licence: MIT

Balled-up jeans are untangled and laid out with both legs straight. RoboTurk (real, Sawyer), episode 1154, 0 to 12 s, MIT licence.

The jeans are a real cloth: a front and a back of denim, sewn at the sides, the inside of the legs and the crotch, open at the waist and both cuffs (269 nodes, edges of 30 mm). The heap: the jeans were folded in zigzag, lifted at their middle and
let fall in the engine (camera overlays); of several such heaps the one that has no place where cloth runs through cloth. It is wider than the ball in the film (375 x 230 mm, 92 high). What one takes hold of brings two or three layers along, and a flat
layer slips out of the jaws.
As in the film the way is: take the waist, hold it high until both legs hang down, lay the cuffs down and move away over them. The path is ours, found with the places of the nodes in view.
Measured in the front picture (640 x 480): ball 240 x 174 mm, waist 246, length 580, a leg lying flat 102 mm, all at 1.45 mm/px, which is a guess (a child's size). Table 980 x 740 mm: guess.
Guesses: denim of 354 g/m2 (engine/materials.py); no pockets, no button, no elastic: in the film an elastic band gathers the waist, and at the end it lies open; here it may stay crumpled. White wall without the robot's stand.
"""
from pathlib import Path

import numpy as np

from engine.materials import SHEETS
from engine.soft import double

LONG, WIDE, CROTCH = 19, 4, 7                            # cells: length, width of half the jeans, where the legs part
STEP, ACROSS = .0305, .03075


def jeans():
    """Net of a front and a back, sewn at both sides, at the inside of both legs and at the crotch; open at the waist and at both cuffs. x from the waist to the cuffs."""
    at, p, tri = {}, [], []
    for i in range(LONG+1):
        for j in range(-WIDE, WIDE+1):
            if i <= CROTCH or j:
                at[i, j] = len(p); p.append((i*STEP, j*ACROSS))
    for i in range(LONG):
        for j in range(-WIDE, WIDE):
            if i < CROTCH or j not in (-1, 0):
                a, b, c, d = at[i, j], at[i+1, j], at[i+1, j+1], at[i, j+1]
                tri += [(a, b, c), (a, c, d)]
    seam = [k for (i, j), k in at.items() if abs(j) == WIDE or i >= CROTCH and abs(j) <= 1]
    n, back = double(np.array(p), np.array(tri), seam, 2*SHEETS['denim']['half'])
    both = lambda i, js: sorted({k for j in js for k in (at[i, j], int(back[at[i, j]]))})
    L, R = range(-WIDE, 0), range(1, WIDE+1)
    return n, dict(waist=both(0, range(-WIDE, WIDE+1)), waist_left=both(0, [-WIDE]), waist_right=both(0, [WIDE]), crotch=both(CROTCH, [0]), cuff_left=both(LONG, L), cuff_right=both(LONG, R),
                   knee_left=both(13, L), knee_right=both(13, R), hip_left=both(CROTCH, L), hip_right=both(CROTCH, R))


NET, PARTS = jeans()
LOW = np.asarray(NET[0])[:, 0] > (CROTCH+2)*STEP                 # the legs from 6 cm below the crotch
saved = Path(__file__).with_name('straighten_jeans.npz')
scene = dict(
    title='Untangle the balled-up jeans and lay them out on the table: both legs stretched out straight next to each other, not crossing, and the waist beyond the top of the legs, not folded back over them. The waist itself may stay crumpled', task='straighten_jeans', exposure=.75,
    objects=[dict(name='table', model='coffee_green_table', at=[0, 0, 0])],
    sheets=[dict(name='jeans', stuff='denim', net=NET, parts=PARTS, start=np.load(saved)['start'] if saved.exists() else NET[0]+[-.29, 0, .01], colour=(.035, .085, .18))],
    views=[dict(eye=(.0, -.62, .66), target=(0, .02, 0), fov=66)],
)


def success(r):
    c = r.sheet('jeans')
    p, m = c.p, {k: c.part(k).mean(0) for k in PARTS}
    leg = {k: np.linalg.norm(c.part('cuff_'+k)-m['crotch'], axis=1).max()/((LONG-CROTCH)*STEP) for k in ('left', 'right')}           # inside of a leg, from the crotch to the cuff: 1 = straight
    along = ((m['cuff_left']+m['cuff_right'])/2-m['waist'])[:2]
    along /= np.linalg.norm(along)
    beside = [float((m[k+'_right']-m[k+'_left'])[:2] @ [-along[1], along[0]]) for k in ('hip', 'knee', 'cuff')]                        # one leg beside the other: at the top, at the knee, at the cuff
    apart = min(b*np.sign(beside[0]) for b in beside)
    beyond = float((m['crotch']-m['waist'])[:2] @ along)
    high = p[LOW, 2].max()
    return dict(legs_straight=min(leg.values()) > .93, not_crossed=apart > .08, legs_flat=high < .055, waist_beyond=beyond > .10, on_table=p[:, 2].min() > -.01 and (abs(p[:, :2]) < [.489, .369]).all(), let_go=c.let_go(), still=c.still() < .004,
                left_share=leg['left'], right_share=leg['right'], apart_mm=1e3*apart, beyond_mm=1e3*beyond, legs_high_mm=1e3*high, highest_mm=1e3*p[:, 2].max())
