"""Cupboard in HD-EPIC P01-20240204-142301, mm."""
import numpy as np

from models import kit as K


@K.model
def high_cabinet():
    ivory, navy = K.material('ivory', (.83, .8, .74), .62), K.material('paint', (.10, .14, .18))
    glass, steel = K.material('glass', (.72, .83, .85), .16, clear=.74), K.material('hinge', (.39, .38, .37), .35, .5)
    wood = K.material('wood', (.6, .38, .24))
    specs = (('floor', (-319, 0, -18), (275, 315, 0), ivory), ('wall', (-319, 302, 0), (275, 315, 550), ivory),
             ('left', (-319, 0, 0), (-301, 302, 550), ivory), ('right', (257, 0, 0), (275, 302, 550), ivory),
             ('ceiling', (-301, 0, 530), (257, 302, 550), ivory), ('shelf', (-301, 12, 247), (257, 302, 253), glass),
             ('door', (-321, -20, -20), (-133, 0, 549), navy), ('open', (263, -288, -20), (281, 0, 549), navy),
             ('hinge', (221, 0, 69), (257, 72, 105), steel), ('trim', (-319, 0, -53), (275, 20, -18), navy),
             ('counter', (-760, -620, -598), (760, 310, -560), wood))
    parts = [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in specs]
    prof = K.mm([(0, 112), (31, 112), (40, 0), (37, 0), (28, 108), (0, 108)])
    for x in (-167, -68, 38, 146):
        parts.append(K.move(K.revolve('tumbler', prof, glass, 24), (x*.001, .12, .253)))
    return parts


@K.model
def inverted_mug(r=37, h=95, rgb=(.8, .8, .8), smoke=False):
    m, t = K.material('glaze', rgb, .23, clear=.14 if smoke else 0.), 3 if smoke else 4
    prof = [(0, h-5), (r-t, h-5), (r-t, .5), (r-t+.5, 0), (r-.5, 0), (r, .5),
            (r, h-5), (r-2, h-2), (r-5, h), (r-9, h), (r-10, h-2), (0, h-2)]
    ring = K.revolve('mug', K.mm(prof), m, 32)
    a = .65*r
    p = np.array([(r-1, .24*h), (r+.82*a, .24*h), (r+1.18*a, .36*h), (r+1.18*a, .59*h), (r+.9*a, .76*h), (r-1, .76*h)])
    return [ring, K.sweep('loop', [(x*.001, 0, z*.001) for x, z in K.smooth(p, 4)], K.circle(.005, 10), m, (0, 1, 0))]


@K.model
def blue_flask():
    m = K.material('blue', (.06, .14, .28))
    return [K.revolve('flask', K.mm([(0, 0), (34, 0), (34, 134), (16, 153), (16, 181), (0, 181)]), m, 24),
            K.box('cap', (-.018, -.018, .181), (.018, .018, .197), K.material('orange', (.9, .39, .12)), .004, 2)]
