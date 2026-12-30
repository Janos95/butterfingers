"""Source: https://www.youtube.com/watch?v=e31aP1w0jc0 | 295–310 s | Licence: CC BY

Press the black rubber ring all the way into the groove of a coffee machine's brewing head, from below. YouTube e31aP1w0jc0, 295 to 310 s (CC BY), one hand.

In the film: 255 to 265 s the ring is shown in the hand; 295 to 305 s it goes up from below, one side first, then the hand goes round with a closed finger; at 310 s it sits evenly. The sim starts in the middle of that: one side is in,
the opposite side hangs 6 mm lower, under the groove's mouth. Setting the first side in is left out (our jaws are too thick to hold the ring by its edge under the head); so is the second half, turning the coffee holder in.

Seen only on seven small pictures (320 x 180): YouTube refused the film. Sizes are those of the standard part: ring 73 x 57 x 8 mm for an E61 head (8 mm is what the shops give for most of these machines).
From the pictures: the head's look, lever to the left, steam pipes to both sides, drip tray, red door and white wall.
NOT MEASURED: depth of the groove (6 mm, so 2 mm of the ring stand out when it sits and .8 mm of it lie lower than the shower screen, as they must for the coffee holder to press on it) and how deep its mouth lies in the head
(14 mm over the rim). Guessed: rim 230 mm over the counter, tray 95 mm, body of the machine, hardness 75 Shore A, friction .8.
Fit: the ring is .1 mm (radius) too big for the groove's outer wall and .2 mm free of the inner one. The collar's bore is .5 mm wider than the ring.

The rubber is a real elastic ring (engine/solids.py, 144 points). Pressed in at one place it comes out a little at the next, and it springs back about 1 mm behind the finger. After one round one side still hangs 1.2 to 1.4 mm: it looks done.
"""
import numpy as np

from engine.solids import sleeve

HEAD, RIM = np.array([.56, .0]), .230                    # middle of the head on the counter; height of its lower rim
A, B, HIGH = .0285, .0365, .008                          # the ring
TOP = RIM+.020                                           # end of the groove
HAND, UP = np.array([.44, .00, .165]), 25.               # tips of the fingers at the start, pointing at the head and up by UP degrees
IN, LOW = 160., .0075                                    # which side of the ring sits already (degrees, 0 = towards the machine, 90 = left); how far the opposite side hangs
RUBBER = dict(law='neo_hookean', young=7.0e6, nu=.47, density=1300, mu=.8, radius=.001, slow=.0005)          # 75 Shore A by Gent's formula; EPDM or nitrile

ring, cells = sleeve([(0., A, B), (HIGH/2, A, B), (HIGH, A, B)], 24)          # corners on the true circles: they alone touch the groove
turn = np.arctan2(ring[:, 1], ring[:, 0])-np.radians(IN)
low = LOW*np.clip((1-np.cos(turn)-.6)/1.4, 0, 1)**1.2         # how far each point hangs below its seat at the start: one side is in, the other below the groove's mouth
scene = dict(
    title="The black rubber ring sits all the way up in its groove inside the coffee machine's brewing head, evenly all round, and stays there", task='rubber_ring_in_head', exposure=.5, physics=dict(substeps=4, searches=4),
    objects=[
        dict(name='machine', model='e61_machine', at=[*HEAD, 0]),
        dict(name='kitchen', model='grey_coffee_corner', at=[*(HEAD+[.04, 0]), 0]),
        dict(name='room', model='pipette_room', at=[0, 0, -.15]),
        dict(name='stand', model=('robot_stand', dict(x0=-.13, half=.13, ground=-.90)), at=[0, 0, 0]),
    ],
    sheets=[dict(name='ring', stuff='gasket_rubber', material=RUBBER, bricks=(ring, cells), at=[0, 0, 0], start=ring+[*HEAD, TOP-HIGH]-low[:, None]*[0, 0, 1], colour=(.02, .02, .022))],
    views=[dict(eye=(.17, .42, .13), target=(.55, .0, .235), fov=42)],
)


def success(r):
    """Every point of the ring's lower face is up in the groove (within 1 mm; it springs back behind the finger, and a side that was not pressed again hangs 1.2 to 1.4 mm), and it stays there without the hand."""
    x = r.nodes[:, r.e.soft.parts[r.e.soft.names.index('ring')]]
    p, hand = x[-1].astype(float), r.frame('hand')[1]
    c, off = p.mean(0), np.linalg.norm(p[:, :2]-HEAD, axis=1)
    hang = 1e3*(TOP-HIGH-p[ring[:, 2] == 0, 2])          # how far each point of the lower face hangs below its seat, mm
    return dict(sits_all_round=hang.max() < 1. and hang.min() > -.5, in_the_groove=off.max() < .0369 and off.min() > .0279, still=1e3*np.linalg.norm(x[-1]-x[-51], axis=1).max() < .1,
                released=np.linalg.norm(p-hand, axis=1).min() > .02, hangs_mm=float(hang.max()), best_mm=float(hang.min()), off_mm=1e3*float(np.linalg.norm(c[:2]-HEAD)))
