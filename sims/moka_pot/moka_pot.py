"""Source: https://epic-kitchens.github.io/2024 (dataset) | 122–137 s, 44–52 s | Licence: CC BY-NC 4.0

two arms. Put a moka pot together: funnel into the kettle, pot onto its thread, screwed down. Video: EPIC-KITCHENS P22_14, 122 to 137 s (and P22_16, 44 to 52 s), CC BY-NC 4.0.

As in the film the kettle stands on the counter, the funnel with its coffee is in the right hand, the pot stands beside. The steps build on each other: hold the kettle; the funnel's tube and basket down through the neck (.6 mm of air a side) until its edge lies on the rim;
fetch the pot; set it level on the neck, so that the threads catch; four half turns with a new grip each, while the other hand holds the kettle against them. A funnel that does not lie flat keeps the pot from closing; a pot set on askew does not catch.
Size from the hand in the film (+- 10 %): 62 across the flats, neck 47, funnel's edge 46.4. Guesses: thread of 4 mm a turn and 1.75 turns, weights .13, .045 and .19 kg.
STAND-IN: threads by their true shape, but computed for neck and collar only (engine/threads.py); no water in the kettle; the coffee is a solid; the pot's lid is shut and fast. The film ends with the pot on the stove, here it stays on the counter.
Hidden: tube and basket in the kettle; the threads under the collar.
"""
import numpy as np

from engine import threads
from engine.materials import loose

TABLE, RIM, PLATE = 0., .062, .0015                      # counter; the kettle's rim; the funnel's edge
SEAT = RIM+PLATE
POT = np.array([.175, .045, TABLE+.0117])
scene = dict(
    title='Put the moka pot together on the counter: the funnel with the coffee sits in the lower part, the upper part is screwed down tight on it, and both hands have let go', task='moka_pot', hands=2, exposure=1., holding=.0455, floor=-.74, metric_contacts=True,
    objects=[
        dict(name='kettle', model='moka_kettle', at=[0, 0, TABLE+.0002], **loose('metal', .13), **threads.seat(.022, 1e5)),
        dict(name='funnel', model='moka_funnel', at=[.110, -.060, TABLE+.200], **loose('metal', .045)),
        dict(name='pot', model='moka_pot', at=POT.tolist(), yaw=90, thread_mu=.18, **loose('metal', .19)),
        dict(name='counter', model=('white_leg_table', dict()), at=[0, .22, TABLE], yaw=180),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=1.4)), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(.08, -.55, .38), target=(.05, .0, .06), fov=45), dict(eye=(.40, -.45, .38), target=(.05, .0, .06), fov=45)],
)


def success(r):
    (K, k), (F, f), (P, p) = r.frame('kettle'), r.frame('funnel'), r.frame('pot')
    lies, sits = K.T @ (f-k)-[0, 0, RIM], K.T @ (p-k)-[0, 0, SEAT]
    lean = lambda A, B: np.degrees(np.arccos(min(1, (A.T @ B)[2, 2])))
    away = lambda h: min(np.linalg.norm(r.frame(h)[1]-q) for q in (p+[0, 0, .05], k+[0, 0, .03])) > .05
    free = all(away(h) or r.released('kettle', 'pot', hands=(h,), clearance=.002) for h in ('hand', 'hand2'))
    return dict(funnel_in=abs(lies[2]) < .0008 and np.hypot(*lies[:2]) < .002 and lean(K, F) < 2, screwed_down=-.0008 < sits[2] < .0002 and np.hypot(*sits[:2]) < .001, level=lean(K, P) < .6,
                stands=abs(k[2]-TABLE) < .002 and K[2, 2] > .999, still=max(r.speed(q) for q in ('kettle', 'pot')) < .02, let_go=free,
                funnel_mm=1e3*lies[2], open_mm=1e3*sits[2], lean=lean(K, P), turned=np.degrees(np.arctan2(*(K.T @ P)[[1, 0], 0])))
