"""Things of DROID's WEIRD recordings of 11 December 2023 on the long maple table: a set of coloured foam blocks (all of one measure, 37 mm, or two or four times that), light plastic bowls, a tape dispenser.
Sizes: one fit over 45 blocks in four recordings, about 330 corners clicked in both room cameras, misses 1 to 3 px (2 to 4 mm); the thickness is also the jaws' recorded gap (37 mm)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.kit import TEX, model

U = .0370                                                # the blocks' measure: thickness, and the width of a bar
FOAM = dict(red=(.80, .20, .10), blue=(.08, .22, .62), green=(.10, .66, .44), purple=(.36, .24, .62), yellow=(.86, .84, .20), peach=(.93, .66, .32))


def _hash(rgb):
    return '%02x%02x%02x' % tuple(int(255*c) for c in rgb)


def _foam(rgb):
    return K.material('produce_foam_'+_hash(rgb), rgb, .85)


@model
def produce_block(kind='bar', rgb=(.36, .24, .62), hole=.0425, step=.005):
    """Foam building block, its foot at z = 0, its middle over the origin, points every 5 mm where jaws take it.
    square 74 x 74 x 36 lying · ring: the same with a round hole through it · bar 74 along x, 37 wide and high · arch: a bar with a half round gate through its foot along y ·
    bridge: 150 x 37 x 73 standing on its two feet · roll 37 x 73, long_roll 37.5 x 149, both standing · triangle: a right angle with legs of 72, lying · wedge: the same standing on its longest side, ridge along y ·
    ring_up: the ring standing on its edge, 74 wide along x, its hole along y · arch_flat, bridge_flat: lying on the side, the gate open towards +y."""
    from models.lab_tableware import _dense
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
    _dense(ob, lo, hi, step)
    return [ob]


@model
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


@model
def produce_tape_dispenser():
    """Black desk dispenser with a roll of clear tape, along x, its blade at +x, foot at z = 0."""
    black, white, steel = K.material('produce_disp', (.030, .030, .032), .45), K.material('produce_tape', (.80, .81, .80), .4), K.material('produce_blade', (.6, .6, .6), .3, .9)
    line = [(-.070, 0), (.070, 0), (.078, .034), (.074, .036), (.035, .020), (-.005, .020), (-.030, .050), (-.058, .058), (-.070, .040)]
    ob = K.extrude('dispenser', line, -.026, .026, black, .002, 1, axes='xzy')
    ring = K.revolve('tape', [(.0135, -.0095), (.0270, -.0095), (.0270, .0095), (.0135, .0095)], white, 40)
    return [ob, K.move(ring, (.004, 0, .0475), (90, 0, 0)), K.box('blade', (.0745, -.012, .0362), (.0775, .012, .0385), steel)]


@model
def carrot(length=.133, r=.0190, stalk=.0085):
    """Smooth orange toy carrot with its bunch of leaves, along x: tip at +length, its shoulder at 0, leaves to -.080; the axis is z = 0. The soft leaves are drawn stiff: a flat stalk `stalk` thick (along y) where
    the jaws take it, with points every 4 mm, then a tuft."""
    from models.lab_tableware import _dense
    orange, green = K.material('carrot', (.93, .30, .02), .3), K.material('produce_leaves', (.10, .20, .055), .8)
    side = [(0, 0), (.0080, 0), (.0140, .0025), (.0178, .009), (r, .018), (.0186, .036), (.0165, .060), (.0135, .084), (.0098, .107), (.0060, .125), (.0028, length-.0008), (0, length)]
    body = K.move(K.revolve('carrot', side, orange, 32), (0, 0, 0), (0, 90, 0))
    lo, hi = (-.0400, -stalk/2, -.0065), (.0030, stalk/2, .0065)
    st = K.box('stalk', lo, hi, green, .0015, 1)
    _dense(st, lo, hi, .004)
    parts = [body, st]
    for i, (a, b, l) in enumerate(((0, 0, .046), (24, 14, .040), (-22, 10, .042), (8, -24, .040), (-10, -20, .038), (14, 28, .036))):
        leaf = K.extrude(f'leaf_{i}', [(0, -.003), (-.012, -.009), (-.018, -.005), (-.026, -.010), (-.033, -.005), (-l, 0), (-.033, .005), (-.026, .010), (-.018, .005), (-.012, .009), (0, .003)], -.0014, .0014, green)
        parts.append(K.move(leaf, (-.0360, 0, .002*(i-2)), (30*(i % 3-1), b, a)))
    return parts


@model
def big_pepper(length=.080, r=.036):
    """Green toy pepper lying on its side, stem towards +x; its underside is flat at z = 0."""
    skin, stem = K.material('produce_pepper', (.060, .215, .020), .22), K.material('produce_stem', (.10, .20, .05), .6)
    up = r*.90
    loops = []
    for s, q in ((0, .34), (.03, .62), (.10, .84), (.25, .97), (.45, 1.), (.68, .97), (.86, .86), (.96, .64), (1., .34)):
        loops.append([(length*(s-.5), q*r*(1-.075*(1-abs(cos(1.5*a)))-.0)*cos(a), max(.0004, up+q*r*(1-.075*(1-abs(cos(1.5*a))))*sin(a))) for a in [2*pi*i/36 for i in range(36)]])
    body = K.loft('pepper', loops, skin)
    st = K.sweep('stem', [(length/2-.010, 0, up), (length/2+.010, 0, up), (length/2+.022, .004, up+.006), (length/2+.032, .010, up+.010)], K.circle(.0042, 10), stem)
    return [body, st]


@model
def produce_lunch_box(length=.2276, width=.1130, height=.0620, foot=.90, wall=.0026):
    """Open plastic lunch box, long along x: yellow sides, a pale clouded band at the rim. Drawn solid. Stands on z = 0."""
    yellow, pale = K.material('produce_box_yellow', (.86, .82, .05), .35), K.material('produce_box_pale', (.80, .82, .76), .35)

    def ring(z, w=0.):
        f = foot+(1-foot)*z/height
        a, b = length/2*f-w, width/2*f-w
        return [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), max(.004, .0260*f-w), 7)]
    out = [.0, .012, .024, .036, .0455, .0460, .054, height-.0008]
    ob = K.loft('box', [ring(0, .003), *(ring(z) for z in out[1:]), ring(height, .0008), ring(height, wall-.0006), *(ring(z, wall) for z in (height-.001, .054, .036, .020, .006)), ring(.0035, wall+.003)], yellow)
    K.paint(ob, pale, lambda c, n: c.z > .0457 or c.z < .0050)
    return [ob]


@model
def wicker(a=.1168, b=.0851, height=.0455, foot=.68, wall=.0070, tone='pale'):
    """Low oval basket of split cane, long along x, its walls leaning far out. Stands on z = 0; rings of points every 4 mm at the rim, where jaws take it."""
    from models.pencil_pear_and_fries import _wicker
    light, dark = dict(pale=((250, 240, 196), (196, 176, 116)), brown=((214, 160, 96), (120, 74, 34)), dull=((206, 178, 124), (120, 92, 52)))[tone]
    cane, n = K.material(f'produce_cane_{tone}', rough=.75, image=_wicker(TEX/f'produce_cane_{tone}.png', light, dark)), 72
    f = lambda z: foot+(1-foot)*(z/height)**.85
    ring = lambda z, w=0.: [((a*f(z)-w)*cos(2*pi*k/n), (b*f(z)-w)*sin(2*pi*k/n), z) for k in range(n)]
    up = np.arange(.0035, height-.002, .004)
    ob = K.loft('basket', [ring(0), *(ring(z) for z in up), ring(height-.0012), ring(height, .0012), ring(height, wall-.0012), *(ring(z, wall) for z in up[::-1] if z > .0075), ring(.0060, wall+.001)], cane)
    uv = ob.data.uv_layers['UVMap'].data if ob.data.uv_layers else ob.data.uv_layers.new(name='UVMap').data
    for p in ob.data.polygons:
        flat, mid = abs(p.normal.z) > .95, np.arctan2(p.center.y/b, p.center.x/a)
        for i in p.loop_indices:
            v = ob.data.vertices[ob.data.loops[i].vertex_index].co
            q = np.arctan2(v.y/b, v.x/a)
            q += 2*pi*round((mid-q)/(2*pi))
            uv[i].uv = (v.x/.10, v.y/.10) if flat else (q/(2*pi)*4, v.z/.10)
    return [ob]


@model
def check_board(length=.400, width=.300):
    """White printed board with black squares, long along x, lying on z = 0."""
    white, black = K.material('produce_board', (.88, .88, .86), .5), K.material('produce_board_black', (.03, .03, .03), .5)
    parts = [K.box('board', (-length/2, -width/2, 0), (length/2, width/2, .0050), white, .001, 1)]
    nx, ny = 14, 10
    s = min((length-.03)/nx, (width-.03)/ny)
    parts += [K.box(f'sq_{i}_{j}', ((i-nx/2)*s+.0004, (j-ny/2)*s+.0004, .0051), ((i+1-nx/2)*s-.0004, (j+1-ny/2)*s-.0004, .0053), black) for i in range(nx) for j in range(ny) if (i+j) % 2]
    return parts


@model
def dark_lounge(ground=-.915, far=.895, y0=-1.75, y1=2.05):
    """The long dark stone counter in a lounge with a high window front at dusk. Origin: the counter's near edge, its top at z = 0; x across it, y along it. White wall far on the left, a whiteboard wall on the right,
    blue sofas and armchairs, small round tables with maple chairs. The people and the view outside are left out, but for a dark house front."""
    M = K.material
    stone, wood, steel = M('produce_stone', (.235, .230, .220), .16), M('produce_counter_wood', (.23, .105, .060), .5), M('produce_pull', (.70, .71, .73), .25, .9)
    carpet, wall, concrete = M('produce_carpet', (.27, .25, .24), .9), M('produce_wall', (.78, .75, .70), .8), M('produce_concrete', (.52, .49, .46), .85)
    black, sofa, maple = M('produce_black', (.025, .025, .03), .5), M('produce_sofa', (.045, .065, .16), .85), M('produce_maple', (.55, .36, .20), .5)
    sky, house, board = M('produce_dusk', (.20, .52, .86), .4, emit=1.3), M('produce_house', (.20, .19, .20), .8), M('produce_whiteboard', (.86, .88, .89), .3)
    X, L, R, H = 7.2, 4.4, -3.1, 2.35                                          # window front, left wall, whiteboard wall, ceiling
    parts = [K.box('top', (0, y0, -.040), (far, y1, 0), stone, .003, 2), K.box('body', (.035, y0+.03, ground), (far-.25, y1-.03, -.0402), wood)]
    for i in range(int((y1-y0)/.46)):
        y = y0+.05+.46*i
        parts += [K.box(f'front_{i}', (.016, y, -.235), (.0348, y+.45, -.055), wood, .002, 1), K.box(f'door_{i}', (.016, y, ground+.10), (.0348, y+.45, -.240), wood, .002, 1),
                  K.sweep(f'pull_{i}', K.smooth([(.0155, y+.17, -.140), (-.012, y+.175, -.140), (-.012, y+.275, -.140), (.0155, y+.28, -.140)], 4), K.circle(.0045, 8), steel, up=(0, 0, 1))]
    parts += [K.box('floor', (-3., R, ground-.05), (X, L, ground), carpet), K.box('ceiling', (-3., R, H), (X, L, H+.05), wall), K.box('left', (-3., L, ground), (X, L+.05, H), wall),
              K.box('right', (-3., R-.05, ground), (X, R, H), wall), K.box('back', (-3.05, R, ground), (-3., L, H), wall), K.box('whiteboard', (2.6, R+.0002, .05), (6.6, R+.012, 1.15), board),
              K.box('window', (X+.10, R, ground), (X+.14, L, H), sky), K.box('pillar', (X-.55, L-.55, ground), (X-.05, L-.02, H), concrete), K.box('sill', (X-.02, R, ground), (X+.06, L, ground+.12), black),
              K.box('house', (X+.06, -1.2, ground+.12), (X+.09, 1.9, .42), house), K.box('house_far', (X+.06, 1.9002, ground+.12), (X+.09, 3.6, .12), house), K.box('roof', (X+.0605, -2.6, .36), (X+.0895, -.60, .60), house)]
    parts += [K.box(f'bar_{i}', (X-.02, y-.025, ground+.1202), (X+.05, y+.025, H), black) for i, y in enumerate(np.linspace(R+.10, L-.60, 7))]
    parts += [K.box(f'rail_{i}', (X-.0198, R, z-.025), (X+.0498, L-.56, z+.025), black) for i, z in enumerate((-.02, 1.55))]

    def seat(name, x, y, wide, turn=0, deep=.80):
        w = wide/2
        g = [K.box(name, (-deep/2, -w, .10), (deep/2, w, .43), sofa, .03, 2), K.box(name+'_b', (-deep/2, -w, .4302), (-deep/2+.20, w, .76), sofa, .04, 2)]
        g += [K.box(f'{name}_a{k}', (-deep/2+.2002, y1_, .4302), (deep/2, y1_+.14, .60), sofa, .03, 2) for k, y1_ in enumerate((-w, w-.14))]
        g += [K.box(f'{name}_f{k}', (-deep/2+.05, y1_, 0), (deep/2-.05, y1_+.05, .0998), black) for k, y1_ in enumerate((-w+.05, w-.10))]
        return [K.move(p, (x, y, ground), (0, 0, turn)) for p in g]
    for i, s in enumerate(((2.35, 1.10, 1.95, 0), (3.1, -.55, .85, 0), (4.5, 1.6, .85, 180), (5.6, 2.8, .85, 200), (5.4, .2, .85, 160), (3.2, -1.95, 1.9, 90), (5.3, -1.6, .85, 130))):
        parts += seat(f'sofa_{i}', *s)
    parts += [K.box('side_table', (3.0, .06, ground+.38), (3.5, .52, ground+.42), maple, .004, 1), K.box('side_foot', (3.05, .11, ground), (3.45, .47, ground+.3798), black)]
    for i, (x, y) in enumerate(((2.3, 3.5), (4.3, 3.4), (6.0, -2.4))):
        parts += [K.move(K.revolve(f'table_{i}', [(0, 0), (.24, 0), (.24, .015), (.030, .025), (.030, .70), (.36, .705), (.36, .735), (0, .735)], black, 32), (x, y, ground))]
        for k, a in enumerate((20, 200)):
            c = [K.box(f'chair_{i}{k}', (-.20, -.20, .44), (.20, .20, .458), maple, .006, 1), K.box(f'chair_b{i}{k}', (.185, -.19, .50), (.203, .19, .84), maple, .006, 1)]
            c += [K.box(f'chair_l{i}{k}{j}', (u, v, 0), (u+.022, v+.022, .4398), black) for j, (u, v) in enumerate(((-.19, -.19), (-.19, .17), (.16, -.19), (.16, .17)))]
            c += [K.box(f'chair_p{i}{k}{j}', (.187, v, .4582), (.201, v+.02, .4998), black) for j, v in enumerate((-.16, .14))]
            parts += [K.move(p, (x+.62*cos(a*pi/180), y+.62*sin(a*pi/180), ground), (0, 0, a)) for p in c]
    lamp = M('produce_spot', (1., .95, .86), .5, emit=20.)
    parts += [K.box(f'spot_{i}', (x-.20, y-.20, H-.02), (x+.20, y+.20, H-.0002), lamp) for i, (x, y) in enumerate(((.45, -.90), (.45, .90), (-.80, 0), (3., 1.)))]
    return parts


@model
def dome_button(size=.092, height=.071, r=.041):
    """Black buzzer box with a white cross on its front (-y) and a big orange dome on top; nothing on it moves here."""
    black, orange, tape = K.material('produce_box', (.012, .012, .035), .25), K.material('produce_dome', (.90, .10, .01), .2), K.material('produce_tape_white', (.75, .77, .82), .6)
    a = size/2
    parts = [K.box('box', (-a, -a, 0), (a, a, height), black, .004, 2), K.move(K.revolve('dome', [(0, 0), (r, 0), (r, .004)]+[(r*cos(t), .004+.0385*sin(t)) for t in np.linspace(.12, pi/2-.06, 12)]+[(0, .0425)], orange, 48), (0, 0, height+.0002))]
    for s in (1, -1):
        parts.append(K.move(K.box('tape', (-.034, -.0004 if s > 0 else -.0008, -.0055), (.034, -.0001 if s > 0 else -.0005, .0055), tape), (0, -a, height*.5), (0, 38*s, 0)))
    return parts
