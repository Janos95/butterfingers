"""Crank toy of plastic bricks for crank_toy (Internet Archive, i-made-a-lego-figet-..., Public Domain Mark 1.0). Millimetres here, 2.5 times life size: one stud 20 mm.

Base: middle of its underside. Slider: middle of its underside, groove along x. Disc, pin: middle. Beam: middle, holes along x every 20 mm.
"""
import numpy as np

from models import kit as K

U = 20.                                                  # one stud
FLOOR, DEEP = 8., 10.                                    # floor of the grooves over the table, depth of the grooves
HOLE, PIN = 6.25, 6.0                                    # radii



def rect(x0, y0, x1, y1, r=.6):
    return [tuple(p) for p in K.rounded_rect(K.mm((x0, y0)), K.mm((x1, y1)), r*.001, 2)]


def mats():
    P = lambda n, c: K.material('grinder_brick_'+n, c, .3)
    return dict(azure=P('azure', (.20, .62, .78)), red=P('red', (.62, .08, .13)), grey=P('grey', (.25, .27, .26)),
                brown=P('brown', (.36, .19, .09)), orange=P('orange', (.85, .25, .05)), yellow=P('yellow', (.90, .62, .06)),
                white=P('white', (.86, .86, .83)), black=P('black', (.05, .05, .055)), blue=P('blue', (.05, .16, .50)), beam=P('beam', (.80, .79, .74)))


def hole(part, x, z0, z1, mat, r=HOLE):
    K.cut(part, K.move(K.revolve('h',
                                 K.mm([(0, z0-1), (r+1.2, z0-1), (r+1.2, z0), (r, z0+1.2), (r, z1-1.2), (r+1.2, z1), (r+1.2, z1+1), (0, z1+1)]),
                                 mat, 24), K.mm((x, 0, 0))))


@K.model
def crank_base():
    """Nine studs square, two grooves one stud wide that cross in the middle."""
    c = mats()
    g = 10.0
    parts = [K.extrude('floor', rect(-90, -90, 90, 90), 0, .0079, c['grey'])]
    for n, (x0, y0, x1, y1), mat in (('strip_w', (-90, -g, -g, g), 'yellow'), ('strip_e', (g, -g, 90, g), 'grey'), ('strip_m', (-g, -90, g, 90), 'orange')):
        parts.append(K.extrude(n, rect(x0+.02, y0+.02, x1-.02, y1-.02, .1), .00791, .008, c[mat]))
    for sx, sy, a, b in ((-1, 1, 'azure', 'azure'), (1, 1, 'grey', 'red'), (-1, -1, 'azure', 'red'), (1, -1, 'brown', 'azure')):
        for k, mat in enumerate((a, b)):
            e = 1.2
            if sy > 0 and sx < 0:                         # lies across
                X, Y = sorted((sx*g, sx*90)), sorted((g+40*k, g+40*(k+1)))
            else:
                q = (k if sx > 0 else 1-k)
                X, Y = sorted((sx*(g+40*q), sx*(g+40*(q+1)))), sorted((sy*g, sy*90))
            lo, hi = (X[0]+.05, Y[0]+.0), (X[1]-.05, Y[1]-.0)
            parts.append(K.loft(f'tile_{sx}_{sy}_{k}', [[(*p, z*.001) for p in rect(lo[0]+d, lo[1]+d, hi[0]-d, hi[1]-d)] for z, d in ((FLOOR+.01, 0),
                    (FLOOR+DEEP-e, 0), (FLOOR+DEEP, e*.6))], c[mat]))
    return parts


@K.model
def crank_slider():
    """White slider, four studs long: hole in the middle, a raised stud plate at each end."""
    c = mats()
    w = 9.7
    bar = K.loft('bar', [[(*p, z*.001) for p in rect(-40+d, -w+d, 40-d, w-d)] for z, d in ((0, 1.), (1., 0), (10.5, 0))], c['white'])
    K.cut(bar, K.revolve('h', K.mm([(0, 2), (HOLE, 2), (HOLE, 9.3), (HOLE+1.2, 10.5), (HOLE+1.2, 12), (0, 12)]), c['white'], 24))
    parts = [bar]
    for s in (-1, 1):
        x = sorted((s*21, s*40))
        parts.append(K.extrude(f'end_{s}', rect(x[0], -w, x[1], w), .01051, .0165, c['white']))
        parts.append(K.move(K.revolve(f'stud_{s}', K.mm([(0, 0), (6, 0), (6, 1.2), (5.7, 1.5), (0, 1.5)]), c['white'], 20), K.mm((s*30.5, 0, 16.51))))
    return parts


@K.model
def crank_disc():
    c = mats()
    d = K.revolve('disc', K.mm([(0, -4), (19.2, -4), (20, -3.2), (20, 3.2), (19.2, 4), (0, 4)]), c['black'], 40)
    hole(d, 0, -4, 4, c['black'])
    return [d]


@K.model
def crank_beam():
    """Fifteen holes."""
    c = mats()
    n = 7*U
    a = np.radians(np.arange(-90, 91, 22.5))
    line = [(n+9.5*np.cos(t), 9.5*np.sin(t)) for t in a]+[(-n-9.5*np.cos(t), -9.5*np.sin(t)) for t in a]
    b = K.extrude('beam', [tuple(K.mm(p)) for p in line], -.0095, .0095, c['beam'])
    for i in range(-7, 8):
        hole(b, i*U, -9.5, 9.5, c['beam'])
    return [b]


@K.model
def crank_pin():
    c = mats()
    return [K.revolve('pin', K.mm([(0, -17.5), (PIN-1.5, -17.5), (PIN, -16), (PIN, 16), (PIN-1.5, 17.5), (0, 17.5)]), c['blue'], 24)]
