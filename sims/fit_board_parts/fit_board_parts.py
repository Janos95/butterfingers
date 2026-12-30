"""Source: https://huggingface.co/datasets/rocochallenge1/roco-gearbox-taskboard (dataset) | 0–123 s | Licence: MIT

Fill the white assembly board: nine grey parts, each in its own place.

Recording: rocochallenge1/roco-gearbox-taskboard (MIT), Piper/taskboard/real/lerobot_v2.1, episode 0, 0 to 123 s: a real robot puts the small and the big gear on their pins, lays the two batteries into their holders, sets the
cap on the pin with the square foot, two keys into their holes, and carries shaft and pin from the stand into the square plate. World: the board's top is z = 0, its middle the origin, the person at -y.
Measured (+-5 %): camera solved from the board's corners and a D cell, see models/assembly_board.py. GUESSED: the play of the fits (.2 to .4 mm to each side), depth of the holes (shaft 14 in the stand, 6 in the
plate, from how far it stands out), that the notch in the cap belongs to the nub on its pin (the film shows both, and the cap low on the pin, not the moment itself), weights as solid prints.
Left out: the empty long hole beside the keys is there, no part belongs to it in the film either. The board does not move (it is taped down). THE PATH IS OURS, in the film's order, with one hand instead of two.
"""
import numpy as np

from engine.materials import loose

SMALL, BIG, KEYED, D_HOLE, R_HOLE = (.1645, .3475), (.1530, .3090), (.1085, .2490), (.1213, .1965), (.0830, .1965)              # as in models/assembly_board.py
SHAFT, PIN, SHAFT0, PIN0, D_CELL, AA_CELL = (.1115, .0850), (.1453, .1232), (.2780, .1950), (.3235, .2520), (.2363, .1005), (.2817, .0955)
KEYS, PLATE, STAND = .011, .010, .016
C = np.array([.204, .1885, 0.])                             # the board's frame, seen from the world
Q = lambda deg: [0, 0, float(np.sin(np.radians(deg/2))), float(np.cos(np.radians(deg/2)))]
W = lambda p, z=0.: (np.array([*p, z+.0001])-C).tolist()
AA_AT, D_AT, SMALL_AT, BIG_AT, CAP_AT, DKEY_AT, RKEY_AT = (.3940, .2860), (.3700, .3560), (.2165, .3640), (.2515, .3320), (.0345, .3520), (.0380, .3000), (.0400, .2480)

scene = dict(
    title='Put the nine loose grey parts into their places on the white board, each pushed all the way down: the small and the big gear on the two round pins, teeth in each other; the big and the small battery lying in their '
          'holders; the round cap on the pin with the square foot, its notch over the nub; the two keys in the holes of their shape; and the thick shaft and the small pin, which stand in the raised block, in the two holes of the '
          'square plate',
    task='fit_board_parts', head=[0, -.5, .6], exposure=.55, clearance=.5,
    objects=[dict(name='small_gear', model=('assembly_gear', dict(teeth=20, face=.010, hub=.0080, total=.020)), at=W(SMALL_AT), quat=Q(0), **loose('plastic', .004)),
             dict(name='big_gear', model=('assembly_gear', dict(teeth=60, face=.009, hub=.0200, total=.020)), at=W(BIG_AT), quat=Q(0), **loose('plastic', .045)),
             dict(name='small_battery', model=('grey_cell', dict(r=.00725, h=.0505, nub=.0027, high=.0010)), at=W(AA_AT), **loose('plastic', .010)),
             dict(name='big_battery', model=('grey_cell', dict(r=.0171, h=.0615, nub=.0047, high=.0015)), at=W(D_AT), **loose('plastic', .062)),
             dict(name='cap', model='notch_cap', at=W(CAP_AT), quat=Q(35), **loose('plastic', .0016)),
             dict(name='d_key', model=('assembly_key', dict(kind='d')), at=W(DKEY_AT), quat=Q(8), **loose('plastic', .006)),
             dict(name='square_key', model=('assembly_key', dict(kind='r')), at=W(RKEY_AT), quat=Q(-6), **loose('plastic', .005)),
             dict(name='shaft', model='assembly_shaft', at=W(SHAFT0, STAND-.014), **loose('plastic', .013)),
             dict(name='pin', model='assembly_pin', at=W(PIN0, STAND-.010), **loose('plastic', .0018)),
             dict(name='board', model='assembly_board', at=(-C).tolist()),
             dict(name='table', model='assembly_table', at=(-C).tolist()),
             dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.6, floor='grey', back='white', left='white')), at=[0, 0, -.76])],
    views=[dict(eye=(-.40, .16, .36), target=(-.01, .01, 0), fov=50), dict(eye=(.27, .44, .34), target=(.03, .02, 0), fov=50)])


def success(r):
    def low(name, p, z, near=.0012, deep=.0010, lean=3):       # a standing part whose foot is at p, at height z
        R, t = r.frame(name)
        return bool(np.hypot(*(t-W(p))[:2]) < near and abs(t[2]-z) < deep and R[2, 2] > np.cos(np.radians(lean)))

    def lies(name, p, z, h, near=.0015):
        R, t = r.frame(name)
        m = R @ [0, 0, h/2]+t-W(p)
        return bool(abs(m[0]) < near and abs(m[1]) < near and abs(m[2]-z) < .0012 and abs(R[1, 2]) > .998)
    names = ('small_gear', 'big_gear', 'small_battery', 'big_battery', 'cap', 'd_key', 'square_key', 'shaft', 'pin')
    n = dict(small_gear=low('small_gear', SMALL, 0), big_gear=low('big_gear', BIG, 0), small_battery=lies('small_battery', AA_CELL, .00925, .0505), big_battery=lies('big_battery', D_CELL, .0191, .0615),
             cap=low('cap', KEYED, .0075), d_key=low('d_key', D_HOLE, KEYS-.009), square_key=low('square_key', R_HOLE, KEYS-.009), shaft=low('shaft', SHAFT, PLATE-.006), pin=low('pin', PIN, PLATE-.006))
    return dict(**n, still=max(r.speed(k) for k in names) < .02, released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in names) > .01)
