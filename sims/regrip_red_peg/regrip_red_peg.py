"""Source: https://functional-manipulation-benchmark.github.io/ (dataset) | 0–25.9 s (nominal 10 fps) | Licence: CC BY 4.0

Take the red peg up from the table, set it into the black stand, take it again from the side and put it upright into the free hole of the brown block. A Franka did it.

Recording: FMB (Functional Manipulation Benchmark, Luo and others), its set `pegboard_multi`, episode 400 (board 2, part 4), licence CC BY 4.0. Shapes: the CAD files of the same project (functional-manipulation-benchmark.github.io), CC BY 4.0.
World: the base of the recorded robot, x forward.

The peg lies flat; upright in the hand it could not go into the hole, the palm would strike the bin's floor or the block. So the hand sets it slanted into the stand (from 9 s), takes it there from another side (18.4 s)
and brings it upright over the hole (23.6 s).

Sizes from the CAD files: peg 100 mm, its thin round end 45 mm long and 15 mm thick, its six-sided end 20 mm across the flats; the holes 19 mm: 2 mm to spare all round. The thin end goes 30 mm through the brown block
and 15 mm into the yellow board below, until the six-sided part sits on the block. Two things differ from the files in the film and were measured there: the stand (walls 48 mm, foot 56 mm) and the bin.
Places: one fit of both side cameras, board and stand to the first picture (median error .7 pixels of 256). Fingers of the recorded robot are longer than the Franka's own: the path is moved along them by 26 mm.
Guesses: all weights (printed plastic, 17 g the peg) and friction, the lean of the bin's walls, everything outside the bin.

The recorded hand path from beginning to end, except: from 22.5 s on the hand is moved by 6 mm and turned by 5 degrees, so that the peg, which lies a little otherwise in these rigid jaws than in the real ones,
comes in straight, and it goes straight down with the recorded height; unchanged, the pin catches on the hole's edge. AND THE END IS OURS: the recording stops with the peg home in the hole and the hand still
closed on it. Letting go and drawing the hand back 12 cm along its fingers (2.2 s) are added.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

TOP = -.00343
BOARD = dict(at=(.4839, -.2089), yaw=91.35)
C, S = np.cos(np.radians(BOARD['yaw'])), np.sin(np.radians(BOARD['yaw']))
SIDE = 640/256


def on(x, y, z):
    """A place of the board's CAD file, from its middle, in the world."""
    return [round(BOARD['at'][0]+C*x-S*y, 5), round(BOARD['at'][1]+S*x+C*y, 5), round(TOP+z, 5)]


HOLE = on(.075, 0, .060)


def lying(x, y, yaw):
    """The peg on one of its six flats, its thick end at x, y, its thin end towards yaw."""
    a = np.radians(yaw)
    u = np.array([-np.cos(a), -np.sin(a), 0])            # its own z, from the thin end to the thick one
    v = np.array([0, 0, 1.])
    e = np.stack([np.cross(v, u), v, u], 1)              # its own y (a flat) points up
    return dict(at=[x-.1*u[0], y-.1*u[1], TOP+.0102], quat=mat_quat(e))


def side(pose, f=206.58*480/256):
    return dict(pose=pose, fov_px=f, width=640, off=(.2, 3.5))


scene = dict(
    title='Put the red peg upright into the free round hole of the brown block, thin end down. The black stand may be used to change the grip', task='regrip_red_peg', start_over='path first', clearance=2., exposure=.9,
    objects=[
        dict(name='peg', model='red_round_peg', **lying(.4996, -.0625, 89.3), **loose('plastic', .017)),
        dict(name='board', model='purple_slot_board', at=on(0, 0, .0002), yaw=BOARD['yaw'], **loose('plastic', 1.0)),
        dict(name='bar', model='brown_slot_bar', at=on(0, 0, .0304), yaw=BOARD['yaw'], **loose('plastic', .11)),
        dict(name='arch', model='green_slot_arch', at=on(0, 0, .0053), yaw=BOARD['yaw'], **loose('plastic', .11)),
        dict(name='blue_peg', model=('red_round_peg', dict(rgb=(.04, .33, .66), name='blue')), at=on(-.075, 0, .0155), yaw=BOARD['yaw']+30, **loose('plastic', .017)),
        dict(name='stand', model='black_stand', at=[.6902, .0256, TOP+.0001], yaw=89.75),
        dict(name='bin', model='grey_bin', at=[0, 0, TOP]),
        dict(name='lab', model='peg_assembly_lab', at=[0, 0, TOP]),
    ],
    views=[side([.4991, -.4499, .2810, -.93, 0, -.01, .38]), side([.5371, .4193, .2921, -.01, -.93, .37, 0])],
)


def success(r):
    ends = r.local([r.frame('peg')[1], r.frame('peg')[1]+.1*r.frame('peg')[0][:, 2]], 'bar')     # thin end and thick end, in the block's frame: hole at x = 75 mm, all the way in: thin end at z = -15 mm
    lean = np.degrees(np.arccos(np.clip((ends[1]-ends[0])[2]/.1, -1, 1)))
    slid = r.local(r.frame('bar')[1], 'board')
    return dict(in_hole=np.linalg.norm(ends[0][:2]-[.075, 0]) < .005, all_the_way_in=ends[0][2] < -.010, upright=lean < 8., block_in_board=np.linalg.norm(slid-[0, 0, .0302]) < .008,
                still=r.speed('peg') < .03, released=np.linalg.norm(r.points('peg')-r.frame('hand')[1], axis=1).min() > .03, too_high_mm=1e3*ends[0][2]+15., lean_deg=lean)
