"""A white built-in counter under a window, its right part 21 cm higher, with toys on it (DROID TRI+52ca9b6a+2023-10-17-11h-32m-12s): two small plastic bowls, a toy car like a tiger, a rabbit, a candle holder, games."""
from math import cos, pi, sin

import numpy as np

from models import kit as K


@K.model
def small_play_bowl(rgb=(.86, .74, .015), r=.0288, foot=.0232, h=.0340, wall=.0018):
    """Small plastic play bowl, round at the rim, eight flat sides below, four little feet. Rings every 3.5 mm where the jaws hold it."""
    m = K.material('bedroom_bowl_%02d%02d%02d' % tuple(round(99*v) for v in rgb), rgb, .32)

    def side(z):
        return foot+(r-foot)*min(1., (z/h))**.62
    zs = [.0032, .0070, .0105]+list(np.arange(.0140, h-.0010, .0035))
    out = [(0, .0020), (foot-.002, .0020)]+[(side(z), float(z)) for z in zs]+[(r, h-.0006), (r-.0006, h), (r-wall+.0004, h),
           (r-wall, h-.0008)]+[(side(z)-wall, float(z)) for z in zs[::-1][:-1]]+[(foot-wall-.0015, .0042), (0, .0042)]
    ob = K.revolve('bowl', out, m, 48)
    for v in ob.data.vertices:                            # the flat sides, fading out towards the rim
        x, y, z = v.co
        q = np.hypot(x, y)
        if q > .012 and z < h*.62:
            a = (np.arctan2(y, x)+pi/8) % (pi/4)-pi/8
            k = 1-(1-cos(pi/8)/cos(a))*(1-z/(h*.62))*.8
            v.co.x, v.co.y = x*k, y*k
    feet = [K.move(K.revolve(f'foot_{i}', [(0, 0), (.0016, 0), (.0020, .0006), (.0020, .0018), (0, .0018)], m, 12),
                   ((foot-.0050)*cos(a), (foot-.0050)*sin(a), 0)) for i, a in enumerate(np.arange(4)*pi/2+.4)]
    return [ob]+feet


@K.model
def dry_erase_marker(length=.121, r=.0088):
    """Green dry-wipe marker with a white print, white cap, lying along x, the cap at +x; its lowest line at z = 0."""
    green, white = K.material('bedroom_expo_green', (.03, .24, .17), .35), K.material('bedroom_mk_white', (.88, .88, .86), .35)
    L = length/2
    m = K.revolve('marker', [(0, -L), (r-.0015, -L),
                             (r, -L+.002)]+[(r, float(z)) for z in np.arange(-L+.008, L-.032, .006)]+[(r, L-.0300),
                             (r+.0004, L-.0295), (r+.0004, L-.002), (r-.001, L), (0, L)], green, 24)
    K.paint(m, white, lambda c, n: c.z > L-.0298 or -.050 < c.z < -.042)
    print_ = [K.box(f'print_{i}', (x, -.0016, 2*r-.0003), (x+.004, .0016, 2*r+.0002), white) for i, x in enumerate((-.030, -.023, -.016, -.009))]
    return [K.move(m, (0, 0, r+.0004), (0, 90, 0))]+[K.move(p, (0, 0, .0004)) for p in print_]


@K.model
def deep_lemon(width=.054, length=.070):
    """Toy lemon lying along x on z = 0, deep yellow (the library's lemon turns pale in this lab's light)."""
    a, r = length/2, width/2
    line = [(-a, .0025), (-a+.0025, .0050), (-a+.0065, .0085)]+[(x*(a-.010), r*(1-abs(x)**2.3)**.55) for x in (-.93+1.86*k/20 for k in range(21))]+[(a-.0065, .0085), (a-.0025, .0050), (a, .0025)]
    return [K.loft('lemon', [[(x, b*cos(2*pi*j/48), r+b*sin(2*pi*j/48)) for j in range(48)] for x, b in line], K.material('bedroom_lemon_peel', (.93, .84, .02), .45))]
