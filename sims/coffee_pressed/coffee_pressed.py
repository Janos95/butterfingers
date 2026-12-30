"""Source: https://epic-kitchens.github.io/2024 (dataset) | 1:24–2:05 | Licence: CC BY-NC 4.0

Dry run of the AeroPress mechanism: filter cap on and locked, turned over, onto the mug, plunger down. EPIC-KITCHENS-100 P04_114, 1:24 to 2:05 (CC BY-NC 4.0, NON-COMMERCIAL).
Chain: filter cap from the counter onto the open end (its lugs go in only every 72 degrees, +-4), turned 43 degrees clockwise to the stop, the coffee maker gripped by its tube and turned over (a cap that is not locked falls off), set onto
the mug with the cap inside its edge (2.5 to 4 mm of play), plunger down by 49.5 mm.
Own path (Franka) 43.7 s.
Guessed: lugs, stops, friction of the plunger (12 N), weights. Left out: water and coffee (only a cake of grounds on the plunger), the paper filter, pressing out the air before turning over. The mug is a plain one of glass.
"""
import numpy as np

from engine.materials import loose

RIM, STROKE = .205, .0495                                 # height of the coffee maker's open end above its foot, way of its plunger
MUG = [-.170, .045, -.0028]

scene = dict(
    title='Lock the black filter cap onto the press, turn it over and stand it on the glass mug with the cap inside the rim. Push the plunger all the way down.', task='coffee_pressed', exposure=1.,
    objects=[
        dict(name='cap', model='filter_cap', at=[-.235, -.120, .0056], yaw=17, **loose('plastic', .015)),
        dict(name='maker', model='press_maker', at=[0, 0, .0002], yaw=0, **loose('plastic', .16), joints=dict(plunger=dict(mass=.09, friction=12., damping=20., mu=.6))),
        dict(name='mug', model='clear_glass_mug', at=MUG, yaw=70, **loose('glass', .32)),
        dict(name='cooker', model='steel_rice_cooker', at=[.245, .165, .0002]),
        dict(name='kettle', model='steel_kettle', at=[-.42, .27, -.0028], yaw=-60),
        dict(name='top', model='kitchen_top', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, -.905]),
    ],
    views=[dict(eye=(.16, -.52, .54), target=(-.11, .0, .11), fov=52), dict(eye=(.36, -.30, .32), target=(-.06, .0, .13), fov=46)],
)


def success(r):
    (C, c), (B, b), (M, m) = r.frame('cap'), r.frame('maker'), r.frame('mug')
    R, p = B.T@C, B.T@(c-b)                                   # the cap as the coffee maker sees it
    turn, high = np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 72, p[2]-RIM          # 58: in the gap between two lugs, 15: against the stop, below 44: at least half of every lug behind a lug of the tube
    q = (b-m)@M                                               # the coffee maker over the mug: its flange (.1865 to .191 from the foot) lies on the mug's edge (.096)
    way = r.angle('maker/plunger')
    return dict(cap_locked=-.0009 < high < .0011 and R[2, 2] > .9995 and np.hypot(*p[:2]) < .0015 and 11 < turn < 44, over=B[2, 2] < -.9990, on_the_mug=abs(q[2]-.191-.096) < .003 and np.hypot(*(q+M.T@B[:, 2]*.191)[:2]) < .006,
                mug_upright=M[2, 2] > .999 and abs(m[2]-r.frame('mug', 0)[1][2]) < .004, pressed=way > STROKE-.003, still=max(r.speed('maker'), r.speed('cap'), r.speed('mug')) < .02,
                let_go=min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('maker', 'cap', 'mug')) > .03, cap_high_mm=1e3*high, cap_turn_deg=turn, above_mug_mm=1e3*(q[2]-.287), way_mm=1e3*way)
