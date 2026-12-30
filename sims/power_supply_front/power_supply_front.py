"""Source: https://diode.zone/videos/watch/6cc0714c-3e50-48b3-9e92-a8f7a632cd0f | 632–764 s | Licence: CC BY-NC

Put the front of a bench power supply (HP/Agilent E3646A) together again. diode.zone (PeerTube), smellsofbikes, "repairing worn out encoder knob on HP/Agilent E36xx power supplies", 632 to 764 s, CC BY-NC (non-commercial).

A chain, every step under the last one: the circuit board goes into the back of the panel (its shaft of 30 mm through a hole, the edges under four bending hooks), the panel is turned up and pushed over four binding posts onto the frame of
the housing until the catches at its sides click, the knob goes onto the flatted shaft.
HIDDEN: hole and supports under the board; whether all four hooks are over its edge; catches and frame behind the panel; the flat in the knob. A board that is not under its hooks lets the panel go on all the same and shows at the end.
SIZES: outside 213 x 133 mm from the maker, the rest by eye from the film (+-10 %). GUESSED: gaps (bushing .5, frame 1.5 to 2.5, knob .15 mm a side), forces of the hooks, weights.
STAND-INS: two blocks of wood hold the panel that the person holds in the hand; no cable between board and housing, no flat nut on the bushing, the dark window strip and the keys are in the panel already, the shaft does not turn, the housing
is fixed. PATH: our own.
"""
import numpy as np

from engine.materials import loose

HOME = (0., 0., .0673)                                   # middle of the panel's face when it is on; the housing looks to -y
STAND = (-.29, -.17)
scene = dict(
    title='Put the front of the power supply together. At the end the green circuit board is clipped into the back of the front panel with its shaft through the round hole, the panel is closed onto the housing all round, and the grey knob is on the shaft.', task='power_supply_front', exposure=1., floor=-.74, clearance=1.,
    objects=[
        dict(name='housing', model='psu_housing', at=list(HOME)),
        dict(name='stand', model='psu_stand', at=[*STAND, 0]),
        dict(name='panel', model='psu_panel', at=[*STAND, .0981], quat=[1, 0, 0, 0], **loose('plastic', .26)),
        dict(name='board', model='psu_board', at=[.2704, -.24008, -.00334], quat=[.99067, .00719, .05164, .1259], **loose('plastic', .12)),
        dict(name='knob', model='psu_knob', at=[.10, -.22, .0002], yaw=20., **loose('plastic', .008)),
        dict(name='table', model=('maple_table', dict(size=(1.4, .95))), at=[-.75, -.47, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.62, -.40, .58), target=(-.01, -.11, .05), fov=45), dict(eye=(.36, -.86, .66), target=(-.02, -.12, .04), fov=45)],
)


def success(r):
    """The board under all its hooks, the panel on the housing with both catches in, the knob home on the shaft, nothing in the hand."""
    P, p = r.frame('panel'); B, b = r.frame('board'); K, k = r.frame('knob')
    A, a = P.T @ B, 1e3*(P.T @ (b-p))                    # the board in the panel: nothing when it is seated
    F = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]]); off = 1e3*(F.T @ (p-HOME))       # the panel from its place, in its own axes
    turn = lambda M: np.degrees(np.arccos(np.clip((np.trace(M)-1)/2, -1, 1)))
    n = 1e3*(B.T @ (k-b))-[72., 41., .8]                 # the knob's back from the face, at the shaft
    away = min(np.linalg.norm(r.points(x)-r.frame('hand')[1], axis=1).min() for x in ('panel', 'knob'))
    return dict(board_in=np.hypot(a[0], a[1]) < 1.8 and abs(a[2]) < .8 and turn(A) < 1., panel_on=abs(off[2]) < 1.2 and np.hypot(off[0], off[1]) < 3. and turn(F.T @ P) < 1.2,
                knob_on=np.hypot(n[0], n[1]) < .8 and -.6 < n[2] < 2.5 and (K.T @ B)[2, 2] > .995, let_go=away > .015, still=max(r.speed('panel'), r.speed('knob')) < .02,
                board_mm=a[2], panel_mm=off[2], knob_mm=n[2], away_mm=1e3*away)
