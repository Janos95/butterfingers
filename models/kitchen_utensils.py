"""Rough kitchen reconstructions. Geometry helpers in mm."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(p):
    return np.asarray(p, float)/1000


def rod(name, a, b, r, mat, n=12):
    a, b = mm(a), mm(b)
    up = np.eye(3)[np.argmin(abs(b-a))]
    return K.sweep(name, [a, b], K.circle(r/1000, n), mat, up=up)


@model
def kitchen_counter():
    from models.room import lamps
    surface = K.material('steel', (.58, .59, .59), .42, .48)
    wall = K.material('wall', (.89, .87, .85))
    return [K.box('drainer', (-.68, -.4, -.04), (.65, .36, 0), surface),
            K.box('back', (-1.6, .37, -.9), (1.6, .41, 1.5), wall),
            *lamps([(-.52, -.28), (.53, -.28)], 1.55)]


@model
def lunch_lid():
    """A moulded PP lid, central web, sloped shoulder and two lips, x normal."""
    mat = K.material('polypropylene', (.96, .91, .85), .36, clear=.67)
    edge = K.subdivide(K.rounded_rect((-.15, -.108), (.15, .108), .065, 12), .005)
    # Concentric rounded rectangles. Keep the straight runs on the lip sampled.
    def loop(x, d):
        u = np.array(edge)
        c = np.clip(u, [-.085, -.043], [.085, .043])
        return np.c_[np.full(len(u), x*.001), u+(c-u)*d/65]
    profile = [(-3, 22), (-3, 16), (-5, 13), (-5, 9), (5, 9), (5, 7.5),
               (-5, 7.5), (-5, 1.6), (6.5, 1.6), (6.5, 0), (-6.5, 0),
               (-6.5, 13.5), (-4.5, 16.5), (-4.5, 22)]
    return [K.loft('lid', [loop(*v) for v in profile], mat)]


@model
def wire_dryer():
    m = K.material('chrome', (.65, .66, .67), .29, .75)
    parts = []
    for s in (-1, 1):
        for y, z, r in [(137.5, 155, 2.5), (35, 80, 2), (169, 4, 2.5)]:
            parts.append(rod('rail', (-229, s*y, z), (229, s*y, z), r, m))
        for x in (-229, 229):
            parts.append(rod('leg', (x, s*137.5, 155), (x, -s*169, 4), 2.5, m))
            parts.append(rod("foot", (x, s*158, 4), (x, s*176, 4), 4, m))
        for x in np.arange(-12.5, 13)*17.1:
            parts.append(rod('rib', (x, s*137.5, 155), (x, 0, 58), 1.1, m, 8))
    parts.append(rod('spine', (-229, 0, 58), (229, 0, 58), 2, m))
    # Lower shelf for utensils and the pan, on the near side.
    for y, z in ((-290, 95), (-115, 42)):
        parts.append(rod('shelf', (-229, y, z), (229, y, z), 2.5, m))
    for x in np.arange(-13, 14)*17.1:
        parts.append(rod('shelfwire', (x, -290, 95), (x, -115, 42), 1.1, m, 8))
    for x in (-229, 229):
        parts.append(rod('end', (x, -290, 95), (x, -115, 42), 2.5, m))
        parts.append(rod("support", (x, -115, 42), (x, -115, 31), 2, m))
    return parts


@model
def wood_peel():
    m = K.material('bamboo', (.79, .55, .33))
    return [K.extrude('board', K.rounded_rect((-.157, -.105), (.157, .105), .046),
                      -.006, .006, m, .001, axes='yzx'),
            rod('handle', (0, 146, 72), (0, 220, 72), 8, m)]


@model
def small_pan():
    m = K.material('enamel', (.93, .86, .76))
    pan = K.revolve('pan', mm([(0, 54), (64, 54), (82, 40), (89, 28), (93, 0),
                                (96, 0), (92, 29), (85, 42), (65, 58), (0, 58)]), m, 40)
    return [pan, rod('handle', (88, 0, 14), (294, 0, 14), 11, K.material('wood', (.69, .43, .25)))]
