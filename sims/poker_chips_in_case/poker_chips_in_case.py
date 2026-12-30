"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 61–97.5 s | Licence: Apache-2.0

chain. Put five loose poker chips back on edge into the gaps at the front ends of three rows in a chip case, with two arms.

Recording: lerobot/abc_130k_v3_val, episode 1006, 61 to 97.5 s (Apache-2.0), task "pack up texas hold em set". The right arm takes a chip flat from the table by its rim and holds it upright, the left arm takes it over by its faces from above, sets it into the end of
a row, lets go and presses it down. One orange and black chip, two blue ones, two red ones. In the film the two red ones are taken together and are not seen in their row; the outer row, whose front chips are red, is where I put them.
World: on the table, y into the case, the case's front at y = .02. Sizes: chip 39 x 3.3 mm, its edges broken by .4 mm, and 10.5 g (the usual clay chip), row pitch and case (200 chips, 4 rows) from the wrist pictures with the chip as the measure, +-5 %.
Every row has room for its chips and 2.5 mm more (a guess; in the film about 1 to 3). A chip has to be let go 10 mm above its seat, because the fingers would meet the neighbours and the case's front, and be pressed down after. If the first chip of a row
stands off the others, the second may find no gap (with 1.3 mm of play it did not).
The front chips of each row (5, 5 and 4) are loose, as are the rolls of wrapped chips behind them; the whole row can be moved, spread or lifted.
STAND-INS: a roll of wrapped chips is one piece; the left outer row, cards, dice and blinds are fixed in the case and only for the eye; the case stands parallel to the table's edge and its handle is left out.
THE PATH IS OURS, two Franka arms.
"""
import numpy as np
from engine.materials import loose

ROW, Y0, LONG, Z, T, D = dict(orange=.0635, blue=-.0635, red=.106), .012, .1647, .0315, .0033, .0390
AT = np.array([0., .02, 0.])                             # the case's front on the table
FLAT = {'orange': (.140, -.130), 'blue_1': (.205, -.170), 'blue_2': (.215, -.095), 'red_1': (.075, -.205), 'red_2': (.118, -.212)}
WRAPPED = dict(orange=((25, 'orange'), (18, 'orange')), blue=((25, 'blue'), (17, 'blue')), red=((25, 'purple'), (8, 'red'), (10, 'green'))); LOOSE = dict(orange=5, blue=5, red=4)
EDGE = [-.70710678, 0, 0, .70710678]                     # a chip's axis along y

rows = []
for c in ROW:
    y = AT[1]+Y0+LONG-.0001; p = [AT[0]+ROW[c], Z-.0005+.0001]
    for i, (k, colour) in enumerate(WRAPPED[c]):
        y -= k*T+.00005; rows.append(dict(name=f'{c}_roll_{i}', model=('chip_roll', dict(chips=k, colour=colour)), at=[p[0], y, p[1]], **loose('plastic', .0105*k)))
    for i in range(LOOSE[c]):
        y -= T+.00005; rows.append(dict(name=f'{c}_row_{i}', model=('poker_chip', dict(colour=c)), at=[p[0], y+T/2, p[1]], quat=EDGE, **loose('plastic', .0105)))

scene = dict(title='Put the five loose poker chips back into the open case, each one standing on edge in the gap at the front end of a row: the orange and black chip in the orange row, both blue chips in the blue row, both red chips in the outer row on the right, next to the red ones there. Every chip must stand upright beside the others and all the way down in its row. Then let go',
    task='poker_chips_in_case', hands=2, exposure=1.2, physics=dict(iterations=12), objects=[
    *[dict(name=n, model=('poker_chip', dict(colour=n.split('_')[0])), at=[*p, T/2+.0001], yaw=9, **loose('plastic', .0105)) for n, p in FLAT.items()],
    *rows,
    dict(name='case', model='poker_case', at=AT.tolist()),
    dict(name='table', model='table', at=[0, -.05, 0]),
    dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.03, -.52, .72), target=(.045, -.015, .05), fov=44), dict(eye=(.02, -.26, .26), target=(0, .04, .04), fov=50)])


def success(r):
    out, chips = {}, [*FLAT, *(o['name'] for o in rows if '_row_' in o['name'])]
    for n in chips:
        R, p = r.frame(n); c = n.split('_')[0]
        out[n] = bool(abs(p[0]-AT[0]-ROW[c]) < .0020 and abs(p[2]-Z) < .0020 and AT[1]+Y0-.0005 < p[1] < AT[1]+Y0+LONG+.0005 and abs(R[1, 2]) > .985)
    row = {f'{c}_row_whole': all(out[n] for n in chips if n.startswith(c+'_row')) for c in ROW}
    return dict(**{n: out[n] for n in FLAT}, **row, released=r.released(*FLAT, clearance=.010), still=bool(max(r.speed(n) for n in FLAT) < .01), **{n+'_up_mm': 1e3*float(r.frame(n)[1][2]-Z) for n in FLAT})
