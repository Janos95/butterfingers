"""Straws, a paper napkin and a bar table for the straw puzzle."""
from math import cos, pi, radians, sin

from models import kit as K


def _paint(rgb):
    return K.material(f'grinder_straw_{"_".join(f"{100*c:.0f}" for c in rgb)}', rgb, .35)


@K.model
def straight_straw(length=.203, r=.003, rgb=(.90, .90, .88)):
    """Plain straight straw along x, origin in its middle; open ends 6 mm deep, else full (its weight is given by the sim)."""
    h, i, n = length/2, r-.0004, round(length/.005)                           # rings every 5 mm: with none inside the jaws' width the straw wanders in the grip
    b = K.revolve('straw',
                  [(0, -h+.006), (i, -h+.006), (i, -h), (r, -h), *[(r, -h+2*h*k/n) for k in range(1, n)], (r, h), (i, h), (i, h-.006), (0, h-.006)],
                  _paint(rgb), 16)
    return [K.move(b, rot=(11.25, 90, 0))]                # a flat side to each jaw, as a squeezed straw has


@K.model
def folded_straw(leg=.110, angle=72., r=.003, bend=.0036, rgb=(.90, .90, .88)):
    """Straw folded in its middle: both legs hang down from the fold in the yz plane. Origin where the middle lines of the legs meet; legs are measured from there."""
    a = radians(angle/2)
    d = bend/sin(a)                                      # centre of the bend below the origin
    arc = [(0, bend*sin(t), -d+bend*cos(t)) for t in (-(pi/2-a)+(pi-2*a)*k/10 for k in range(11))]
    foot = lambda s: (0, s*leg*sin(a), -leg*cos(a))
    mid = lambda s, q: tuple(q*u+(1-q)*v for u, v in zip(foot(s), arc[0] if s < 0 else arc[-1]))
    path = [foot(-1), *[mid(-1, 1-k/20) for k in range(1, 20)], *arc, *[mid(1, k/20) for k in range(1, 20)], foot(1)]
    return [K.sweep('straw', path, K.circle(r, 16), _paint(rgb), up=(1, 0, 0))]


@K.model
def napkin(size=.25, thick=.0004):
    """Unfolded paper napkin, lying flat, with the two folds as faint grooves."""
    m, h = K.material('napkin', (.80, .80, .78), .9), size/2
    parts = [K.box(f'q{i}{j}', (-h if i < 0 else .0004, -h if j < 0 else .0004, 0),
                   (-.0004 if i < 0 else h, -.0004 if j < 0 else h, thick), m) for i in (-1, 1) for j in (-1, 1)]
    return parts+[K.box('fold', (-h+.001, -h+.001, 0), (h-.001, h-.001, thick-.00015), K.material('grinder_fold', (.62, .62, .60), .9))]


@K.model
def bar_table(x=.44, y0=-.33, y1=.40):
    """Dark planks of a bar table. The top is z = 0."""
    wood = [K.material(f'grinder_plank{k}', c, .4) for k, c in enumerate(((.075, .028, .018), (.090, .034, .021), (.062, .023, .016)))]
    n = 5
    w = (y1-y0)/n
    parts = [K.box(f'plank_{k}', (-x, y0+k*w+.0008, -.03), (x, y0+(k+1)*w-.0008, 0), wood[k % 3], .001, 1) for k in range(n)]
    parts.append(K.box('under', (-x+.01, y0+.01, -.05), (x-.01, y1-.01, -.0301), wood[2]))
    parts += [K.box(f'leg_{i}{j}', (a-.03, b-.03, -.7497), (a+.03, b+.03, -.0501),
                    wood[2]) for i, a in enumerate((-x+.07, x-.07)) for j, b in enumerate((y0+.07, y1-.07))]
    return parts


@K.model
def stacked_napkins(size=.125, high=.010, n=5):
    """Folded napkins on each other, each a little turned to the side."""
    m = K.material('napkin', (.80, .80, .78), .9)
    t = high/n
    return [K.move(K.box(f'n{k}', (-size/2, -size/2, k*t), (size/2, size/2, (k+1)*t-.0002), m, .0006, 1),
                   rot=(0, 0, (0, 1.6, -.9, 1.1, 0)[k])) for k in range(n)]
