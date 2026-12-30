"""Source: https://hd-epic.github.io/ (dataset) | 263–274 s | Licence: CC BY-NC 4.0

Push both wire beaters of a white hand mixer into their holes. HD-EPIC P05-20240425-201444, 263 to 274 s (CC BY-NC 4.0, non-commercial).

The mixer stands on its heel, its face with the holes upright, 18 cm above the table. The beater with the round collar belongs into the left hole (round mark), the one with the
six-sided collar into the right hole (six-sided mark). Each shank goes in 7 cm level, .4 mm of room on every side; 5 cm deep in the dark four fins must meet the four slots of the drive, otherwise the collar stays 1 cm out.
The two drives stand 45 degrees apart so that the wires of the two beaters pass between each other: a beater picked up as it lies fits the left hole and must be turned by 45 degrees for the right one, and the hand must come in beside the first cage.

Measured in the film, scale from the housing (75 wide, 211 long as shops state for this maker's mixers), +-6 %: holes 32 apart, 31 below the top, 12 wide; shank 70 (+-8) x 11; collars 28 and 22; bare rod 70; cage 80 x 52, four wires.
Guesses: everything inside the holes (depth of the drive, four slots, bevels, .4 mm of play), where the motor stopped (the turn of the two drives), wires 2.2 and rod 4.2 thick, weight 40 g, friction.
STAND-IN: the mixer is fixed to the table (in the film the other hand holds it). The drives do not turn and no spring clicks, the shank stays in by lying in its bore. The film starts with both beaters in the hand, here they lie on the
table, tips towards the mixer. Left out: cable, label, the drawer.
Tried: 15 degrees turned, 1 mm beside and 1 degree of yaw still find their way; 22 degrees turned ends 9 to 10 mm out, 45 degrees or 1 cm beside fails, 1 degree of pitch stops 2 mm out.
THE PATH IS OURS: the film shows bare hands.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
SIMS = Path(__file__).parent

HOLE_X, HOLE_Z, SHANK = .016, .180, .070                    # holes beside the middle and above the table, shank from its tip to the collar (as in models/stool_fasteners.py)


def lying(x, y, yaw, low):
    """place of a beater on the table: tip at x, y, shank pointing along yaw (0 = towards the mixer), on two wires and on its collar, which reaches `low` down"""
    t = np.arctan2(.0197-low, .174-.071); a, c, s = np.radians(yaw), np.cos(t), np.sin(t)
    axis = np.array([np.sin(a)*c, -np.cos(a)*c, s])          # from the tip to the cage
    side = np.array([np.cos(a), np.sin(a), 0]); up = np.cross(axis, side); t = np.pi/4
    M = np.column_stack([np.cos(t)*side+np.sin(t)*up, -np.sin(t)*side+np.cos(t)*up, axis])
    return M


ROUND, SIX = (-.115, -.100, 12., .0140), (.125, -.095, -14., .0108)
def place(p):
    M = lying(*p); return dict(at=[p[0], p[1], p[3]+.0003-.071*M[2, 2]], quat=mat_quat(M).tolist())


scene = dict(
    title='Push the two wire beaters into the white hand mixer: the one with the round collar into the left hole with the round edge, the one with the six-sided collar into the right hole with the six-sided edge, each so far that its collar touches the mixer, and let go of them',
    task='beaters_in_mixer', exposure=.85, holding=.0021, clearance=.3,
    objects=[
        dict(name='round_beater', model='mixer_beater', **place(ROUND), **loose('plastic', .040)),
        dict(name='six_beater', model=('mixer_beater', dict(six=True)), **place(SIX), **loose('plastic', .040)),
        dict(name='mixer', model='white_mixer', at=[0, 0, .0001]),
        dict(name='table', model=('stool_plain_table', dict(size=(1.1, .9), top=(.20, .18, .175), rough=.3)), at=[0, -.10, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.40, -.52, .40), target=(0, -.13, .08), fov=45), dict(eye=(.16, -.26, .24), target=(0, -.02, .17), fov=35)],
)


def success(r):
    M, o = r.frame('mixer', -1); out = {}
    for n, x in (('round', -HOLE_X), ('six', HOLE_X)):
        R, a = r.frame(n+'_beater', -1); p, z = M.T@(a-o), M.T@R[:, 2]              # tip of the shank, its direction from the tip to the cage
        c = p+SHANK*z                                                                # middle of the collar's inner side
        out[n+'_in_its_hole'] = bool(np.hypot(c[0]-x, c[2]-HOLE_Z) < .003 and z[1] < -.99); out[n+'_all_the_way'] = bool(out[n+'_in_its_hole'] and -c[1] < .0015); out[n+'_out_mm'] = -1e3*c[1]
    hand = min(np.linalg.norm(r.points(n+'_beater', 'hand'), axis=1).min() for n in ('round', 'six'))
    return dict(**out, still=max(r.speed('round_beater'), r.speed('six_beater')) < .03, released=hand > .01)
