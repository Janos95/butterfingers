"""Things of DROID's WEIRD recordings of 11 December 2023 on the long maple table: a set of coloured foam blocks (all of one measure, 37 mm, or two or four times that), light plastic bowls, a tape dispenser.
Sizes: one fit over 45 blocks in four recordings, about 330 corners clicked in both room cameras, misses 1 to 3 px (2 to 4 mm); the thickness is also the jaws' recorded gap (37 mm)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K

U = .0370                                                # the blocks' measure: thickness, and the width of a bar

def _hash(rgb):
    return '%02x%02x%02x' % tuple(int(255*c) for c in rgb)


def _foam(rgb):
    return K.material('produce_foam_'+_hash(rgb), rgb, .85)


@K.model
def produce_block(kind='bar', rgb=(.36, .24, .62), hole=.0425, step=.005):
    """Foam building block, its foot at z = 0, its middle over the origin, points every 5 mm where jaws take it.
    square 74 x 74 x 36 lying · ring: the same with a round hole through it · bar 74 along x, 37 wide and high · arch: a bar with a half round gate through its foot along y ·
    bridge: 150 x 37 x 73 standing on its two feet · roll 37 x 73, long_roll 37.5 x 149, both standing · triangle: a right angle with legs of 72, lying · wedge: the same standing on its longest side, ridge along y ·
    ring_up: the ring standing on its edge, 74 wide along x, its hole along y · arch_flat, bridge_flat: lying on the side, the gate open towards +y."""
    if kind in ('ring_up', 'arch_flat', 'bridge_flat'):
        ob, = produce_block(kind.split('_')[0], rgb, hole, step)
        return [K.move(ob, *dict(ring_up=((0, .018, .037), (90, 0, 0)), arch_flat=((0, .01825, U/2), (90, 0, 0)), bridge_flat=((0, .0365, U/2), (90, 0, 0)))[kind])]
    m, h = _foam(rgb), U/2
    if kind in ('roll', 'long_roll'):
        r, L = (.0185, .0730) if kind == 'roll' else (.01875, .1490)
        n = round(L/.005)
        side = [(r, .0012+(L-.0024)*i/n) for i in range(n+1)]
        return [K.revolve('block', [(0, 0), (r-.0012, 0)]+side+[(r-.0012, L), (0, L)], m, 40)]
    if kind == 'ring':
        # a square plate and its hole as one ring of slices, no boolean: 48 around
        a, c, z = [pi/4+2*pi*i/48 for i in range(48)], .037, .036
        out = [(c*cos(t)/max(abs(cos(t)), abs(sin(t))), c*sin(t)/max(abs(cos(t)), abs(sin(t)))) for t in a]
        inn = [(hole/2*cos(t), hole/2*sin(t)) for t in a]
        import bmesh
        bm = bmesh.new()
        lv = [0, .006, .012, .018, .024, .030, z]
        rings = [[bm.verts.new((*p, w)) for p in out] for w in lv]+[[bm.verts.new((*p, w)) for p in inn] for w in lv[::-1]]
        for A, B in zip(rings, rings[1:]+rings[:1]):
            for i in range(48):
                j = (i+1) % 48
                bm.faces.new((A[i], A[j], B[j], B[i]))
        return [K._object('block', bm, m)]
    if kind == 'square':
        lo, hi = (-.037, -.037, 0), (.037, .037, .036)
        ob = K.box('block', lo, hi, m, .001, 1)
    elif kind == 'bar':
        lo, hi = (-.037, -h, 0), (.037, h, .036)
        ob = K.box('block', lo, hi, m, .001, 1)
    elif kind in ('arch', 'bridge'):
        a, H, r = (.0368, .0365, .0190) if kind == 'arch' else (.0750, .0730, .0375)
        line = [(-a, 0), (-r, 0), *[(-r*cos(t), r*sin(t)) for t in np.linspace(0, pi, 21)[1:-1]], (r, 0), (a, 0), (a, H), (-a, H)]
        lo, hi = (-a, -h, 0), (a, h, H)
        ob = K.extrude('block', line, -h, h, m, axes='xzy')
    elif kind == 'triangle':
        q = .024                                         # the corner of the right angle stands at (-q, -q)
        lo, hi = (-q, -q, 0), (.072-q, .072-q, .0365)
        ob = K.extrude('block', [(-q, -q), (.072-q, -q), (-q, .072-q)], 0, .0365, m)
    elif kind == 'wedge':
        lo, hi = (-.0509, -h, 0), (.0509, h, .0509)
        ob = K.extrude('block', [(-.0509, 0), (.0509, 0), (0, .0509)], -h, h, m, axes='xzy')
    else:
        raise ValueError(kind)
    K.bisect(ob, lo, hi, step)
    return [ob]


@K.model
def flat_bowl(rgb=(.05, .45, .75), r=.0590, foot=.0425, height=.0505, wall=.0020, beans=False):
    """Plastic children's bowl with a flat floor and a steep, slightly round side, drawn pale and solid (the real ones let some light through). beans: coffee beans in it and a red toy strawberry on them, all of one piece."""
    m = K.material('produce_bowl_'+_hash(rgb), rgb, .35)
    z = np.linspace(.003, height-.0012, 11)
    side = lambda w: foot+(r-foot)*(w/height)**.62
    out = [(side(w), w) for w in z]
    inn = [(side(w)-wall, w) for w in z[::-1] if w > .0045]
    ob = K.revolve('bowl', [(0, .0006), (foot-.006, .0006), (foot-.004, 0), (foot+.0010, 0)]+out+[(r-.0003, height-.0002), (r-wall+.0004, height)]+inn+[(foot-.0040, .0026), (0, .0026)], m, 64)
    if not beans:
        return [ob]
    dark = K.material('produce_beans', (.13, .08, .055), .5)
    g, n = np.random.default_rng(5), 26
    top = K.revolve('beans', [(0, .0027), (foot-.0045, .0027), (side(.010)-wall-.0004, .010), (side(.021)-wall-.0004, .021), (.030, .0225), (0, .0235)], dark, 40)
    parts = [ob, top]
    for i in range(n):
        a, q = g.uniform(0, 2*pi), .042*g.uniform(.15, 1)**.5
        parts.append(K.move(K.box(f'bean_{i}', (-.005, -.0035, 0), (.005, .0035, .005), dark, .0016, 1), (q*cos(a), q*sin(a), .0215), (0, 0, g.uniform(0, 3))))
    red = K.material('produce_berry', (.86, .13, .05), .45)
    parts.append(K.move(K.revolve('berry', [(0, 0), (.010, .001), (.0180, .008), (.0200, .016), (.0165, .027), (.0085, .037), (0, .040)], red, 32), (-.004, .003, .0216)))
    return parts


@K.model
def produce_tape_dispenser():
    """Black desk dispenser with a roll of clear tape, along x, its blade at +x, foot at z = 0."""
    black, white, steel = K.material('produce_disp', (.030, .030, .032), .45), K.material('produce_tape', (.80, .81, .80), .4), K.material('produce_blade', (.6, .6, .6), .3, .9)
    line = [(-.070, 0), (.070, 0), (.078, .034), (.074, .036), (.035, .020), (-.005, .020), (-.030, .050), (-.058, .058), (-.070, .040)]
    ob = K.extrude('dispenser', line, -.026, .026, black, .002, 1, axes='xzy')
    ring = K.revolve('tape', [(.0135, -.0095), (.0270, -.0095), (.0270, .0095), (.0135, .0095)], white, 40)
    return [ob, K.move(ring, (.004, 0, .0475), (90, 0, 0)), K.box('blade', (.0745, -.012, .0362), (.0775, .012, .0385), steel)]
