"""Source: https://huggingface.co/datasets/WetLabRoboData/lerobot-data-long_horizon3 (dataset) | 26–74.5 s | Licence: CC BY 4.0

A round filter paper is laid into a glass funnel and pressed flat on its bottom with a rod. WetLabRoboData/lerobot-data-long_horizon3 (two UR3e), episode 3, 26 to 74.5 s, CC BY 4.0.

The paper (38 mm) is a real bending sheet and lies on a rack, a third of it over the edge: closing jaws bend it up into a fold, as in the film. Let go over the funnel (40 mm inside at the bottom, 47 mm deep) it stands in
there as a tent, 13 to 19 mm high, and no hand gets in. The rod has to come down on the fold in the middle and at both of its ends: once in the middle leaves 6 mm, beside the fold the other side stands up (7 to 13 mm).
A fold that is pressed all along stays 2.5 to 4.2 mm high, however often it is pressed; the rule allows 5.
White paper on a white bottom behind clear glass; the hand with the rod covers it in the wrist picture.
Measured in the front picture (camera fitted to the rack, 82 x 120 mm): height of rack, glass bottom and rim (46, 135, 182 mm), widths of funnel (40 and 45 mm) and paper (36 to 38 mm), places of all things.
Guesses: the paper is copy paper of 80 g/m2 (engine/materials.py), rod 9 x 9 x 180 mm, 14 g; it lies flat across the cork ring here, in the film it leans. Two arms in the film, one after the other; one arm here. The path is ours.
"""
import numpy as np

from engine.materials import loose

FRIT, BRIM, IN0 = .135, .182, .0200                      # as in models/coffee_and_tools.py
R, RINGS = .0190, 4                                      # radius of the paper, rings of its net


def disc():
    """Nodes (n x 2) and triangles of a round net: a middle and rings of 6, 12, 18 ... nodes."""
    p, first = [(0., 0.)], [0]
    for k in range(1, RINGS+1):
        first.append(len(p))
        p += [(R*k/RINGS*np.cos(2*np.pi*i/(6*k)), R*k/RINGS*np.sin(2*np.pi*i/(6*k))) for i in range(6*k)]
    at, tri = lambda k, i: first[k]+i % max(6*k, 1), []
    for k in range(1, RINGS+1):
        for s in range(6):
            for i in range(k):
                tri.append((at(k-1, s*(k-1)+i), at(k, s*k+i), at(k, s*k+i+1)))
                if i < k-1:
                    tri.append((at(k-1, s*(k-1)+i), at(k, s*k+i+1), at(k-1, s*(k-1)+i+1)))
    return np.array(p), np.array(tri)


scene = dict(
    title='Take the round white filter paper from the pink rack, put it into the glass funnel and press it down with the black rod until it lies flat on the white bottom, with no fold or edge standing up. At the end the rod is out of the funnel again', task='filter_paper_flat', exposure=.9,
    objects=[
        dict(name='funnel', model='frit_funnel', at=[0, 0, .0002]),
        dict(name='rack', model='tip_box', at=[.048, .2346, .0002]),
        dict(name='cork', model='cork_ring', at=[-.258, .017, .0002]),
        dict(name='rod', model='black_rod', at=[-.262, .030, .0305], yaw=100., **loose('plastic', .014)),
        dict(name='bench', model='wooden_lab_table', at=[0, 0, 0]),
    ],
    sheets=[dict(name='paper', stuff='paper', net=disc(), at=(.050, .2896, .0465), colour=(.93, .93, .91))],
    views=[dict(eye=(-.02, -.30, .39), target=(-.105, .07, .085), fov=43)],
)


def success(r):
    c = r.sheet('paper')
    p = c.p-r.frame('funnel')[1]
    rod = r.points('rod')
    high = p[:, 2]-FRIT
    return dict(in_the_funnel=np.hypot(p[:, 0], p[:, 1]).max() < IN0+.0005 and high.min() > -.001, flat=high.max() < .005, rod_out=not ((np.hypot(rod[:, 0], rod[:, 1]) < .024) & (rod[:, 2] > FRIT-.01) & (rod[:, 2] < BRIM)).any(),
                let_go=c.let_go(), still=c.still() < .002, highest_mm=1e3*high.max(), lowest_mm=1e3*high.min())
