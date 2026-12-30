"""The spanner of stool_nut."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.furniture import _dense
from models.kit import model


@model
def short_ring_spanner(length=.094, outer=.0090, flats=.0102, wide=.0075, thick=.0040, edge=.0004):
    """Short stamped ring spanner as it comes with furniture: a closed ring for a six-sided head at one end, a plain flat handle. Origin: middle of the hole, underside at z = 0, handle towards +x;
    two flats lie along the handle. The hole's edges are rounded by `edge`."""
    steel = K.material('workshop_spanner', (.56, .57, .59), .30, .75)
    ring = K.revolve('ring', [(0, 0), (outer-.0006, 0), (outer, .0006), (outer, thick/2), (outer, thick-.0006), (outer-.0006, thick), (0, thick)], steel, 48)
    handle = K.box('handle', (outer-.0022, -wide/2, 0), (length-outer, wide/2, thick), steel, .0005, 2)
    _dense(handle, (outer-.0022, -wide/2, 0), (length-outer, wide/2, thick), (.005, .0025, .002))
    ob = K.join(ring, handle)

    def six(z, a):
        r = a/2/cos(pi/6)
        c = [(r*cos(radians(60*k)), r*sin(radians(60*k))) for k in range(6)]
        return [(p[0]+(q[0]-p[0])*u, p[1]+(q[1]-p[1])*u, z) for p, q in zip(c, c[1:]+c[:1]) for u in (0, .25, .5, .75)]
    e = edge
    hole = K.loft('hole', [six(-.001, flats+4*e), six(-.0001, flats+2.2*e), six(e, flats), six(thick/2, flats), six(thick-e, flats), six(thick+.0001, flats+2.2*e), six(thick+.001, flats+4*e)], steel)
    return [K.cut(ob, hole)]


@model
def ring_driver():
    """Screwdriver beside the stool, as thick and as long as its picture. Origin: middle of the handle's end, blade towards +z."""
    turn = lambda name, rz, mat: K.revolve(name, [(r/1000, z/1000) for r, z in rz], mat, 48)
    return [turn('handle', [(0, 0), (11, 0), (14, 5), (14, 88), (10, 95), (0, 95)], K.material('workshop_driver_grip', (.02, .10, .32), .45)),
            turn('shaft', [(0, 95), (3, 95), (3, 191), (0, 195)], K.material('workshop_driver_steel', (.56, .55, .54), .25, .65))]
