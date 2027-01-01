"""Two houses of the DROID recordings of TRI: a laundry, a crowded wooden table, the gas range with jars, a tiled counter."""
from math import cos, pi, sin

import numpy as np

from PIL import Image, ImageDraw

from models import kit as K, textures as T
from models.tripod_and_dishes import _planks
from models.microwave_and_mugs import shell


def _rod(name, line, r, mat, n=8, up=(0, 0, 1), step=.006):
    P = [np.array(line[0], float)]
    for q in line[1:]:
        q = np.array(q, float)
        k = max(1, int(np.ceil(np.linalg.norm(q-P[-1])/step)))
        a = P[-1]
        P += [a+(q-a)*i/k for i in range(1, k+1)]
    return K.sweep(name, [tuple(p) for p in P], [(r*cos(2*pi*i/n+pi/n), r*sin(2*pi*i/n+pi/n)) for i in range(n)], mat, up)


def _tunnel(name, xs, half, low, top, mat, step=.005, r=.003):
    """Bar along x with a ring of points at every x: half(x) wide, from low(x) to top(x), upper edges rounded by r; points every `step` up its sides, where jaws press."""
    n = max(2, int(np.ceil((top(xs[len(xs)//2])-low(xs[len(xs)//2]))/step)))
    loops, q = [], r*(1-2**-.5)
    for x in xs:
        h, a, b = half(x), low(x), top(x)
        zs = np.linspace(a, b-r, n+1)
        loops.append([(x, h, z) for z in zs]+[(x, h-q, b-q), (x, h-r, b), (x, 0, b), (x, -h+r, b), (x, -h+q, b-q)]+[(x, -h, z) for z in zs[::-1]]+[(x, 0, a)])
    return K.loft(name, loops, mat)


@K.model
def grey_stapler(length=.140):
    """Grey-brown office stapler standing on z = 0, along x: the mouth at 0, the hinge at the far end. Base 35 mm wide, arm 32 mm wide and 58 mm high at the mouth, 47 at the hinge, a dark magazine between."""
    grey, dark = K.material('window_table_taupe', (.33, .30, .26), .45), K.material('window_table_magazine', (.10, .095, .09), .4)
    steel = K.material('window_table_steel', (.60, .59, .57), .3, .85)
    base = K.box('base', (0, -.0175, 0), (length, .0175, .0125), grey, .003, 3)
    plate = K.box('plate', (.006, -.008, .0127), (.026, .008, .0140), steel, .0005, 1)
    top = lambda x: np.interp(x, (.0125, .018, .034, length-.004), (.0545, .0575, .0565, .0470))
    low = lambda x: np.interp(x, (.0125, .030, .090, length-.004), (.0290, .0280, .0225, .0150))
    arm = _tunnel('arm', list(np.arange(.0125, length-.004, .005))+[length-.004], lambda x: .0160, low, top, grey)
    mag = K.box('magazine', (.0145, -.0100, .0185), (length-.020, .0100, .0300), dark, .001, 1)
    post = K.box('post', (length-.034, -.0125, .0100), (length-.008, .0125, .0260), dark, .002, 2)
    body = K.join(K.join(K.join(base, post), mag), arm)
    return [body, plate]


def _oak_top(path):
    n = 1024
    rgb = T._mix([.74, .50, .25], [.62, .39, .17], T._noise(n, n, (70, 2), 5))
    return T._save(path, rgb*(1+.05*(T._noise(n, n, (300, 6), 9)[..., None]-.5)))


def _dark_oak():
    return K.material('window_table_floor', rough=.4, image=_planks(K.TEX/'window_table_floor.jpg', (.33, .17, .085), (.21, .10, .050)))


@K.model
def pale_long_table(size=(1.20, .83), high=.73):
    """Table of pale orange-brown wood: origin on its top at one corner, long side along x, the top's surface at z = 0; four square legs, a rail under the top."""
    a, b = size
    wood = K.material('window_table_oak', rough=.38, image=_oak_top(K.TEX/'window_table_oak.jpg'))
    top = K.box('top', (0, 0, -.022), (a, b, 0), wood, .003, 2)
    parts = [top]
    for i, (x, y) in enumerate(((.0, .0), (a-.060, .0), (.0, b-.060), (a-.060, b-.060))):
        parts.append(K.box(f'leg_{i}', (x+.002, y+.002, -high), (x+.058, y+.058, -.0222), wood, .003, 2))
    parts += [K.box('rail_0', (.0584, .008, -.092), (a-.0604, .026, -.0222), wood, .002, 1),
              K.box('rail_1', (.0584, b-.026, -.092), (a-.0604, b-.008, -.0222), wood, .002, 1),
              K.box('rail_2', (.008, .0584, -.092), (.026, b-.0604, -.0222), wood, .002, 1),
              K.box('rail_3', (a-.026, .0584, -.092), (a-.008, b-.0604, -.0222), wood, .002, 1)]
    for p in parts:
        K.box_uv(p, .8)
    return K.cut_up(parts)


def _chair(tag, x, y, turn, g, paint, seat, cross=False):
    """Wooden chair on the floor g, seen from its seat looking along +x to its back."""
    P = [K.box(f'{tag}_seat', (-.21, -.21, g+.43), (.21, .21, g+.455), seat, .008, 2),
         K.box(f'{tag}_frame', (-.20, -.20, g+.37), (.20, .20, g+.4298), paint, .004, 1)]
    P += [K.box(f'{tag}_leg_{i}', (u-.018, v-.018, g+.0002), (u+.018, v+.018, g+.3698), paint, .004,
                1) for i, (u, v) in enumerate(((-.18, -.18), (-.18, .18), (.18, -.18), (.18, .18)))]
    P += [K.box(f'{tag}_post_{i}', (.180, v-.018, g+.4552), (.212, v+.018, g+.89), paint, .005, 1) for i, v in enumerate((-.185, .185))]
    P += [K.box(f'{tag}_rail', (.185, -.1668, g+.80), (.205, .1668, g+.89), paint, .005, 1),
          K.box(f'{tag}_rail_low', (.185, -.1668, g+.53), (.205, .1668, g+.57), paint, .004, 1)]
    if cross:
        for i, s in enumerate((-1, 1)):
            P.append(_rod(f'{tag}_cross_{i}', [(.190+.010*i, -s*.160, g+.575), (.190+.010*i, s*.160, g+.795)], .0045, paint, 6, (1, 0, 0), .2))
    return [K.move(p, (x, y, 0), (0, 0, turn)) for p in P]


@K.model
def window_table_room(ground=-.732, light=9., day=5.):
    """Corner of a dining room, in the frame of pale_long_table (its corner at the origin, long side along x): green-beige boards, a bright window with a blind behind the table's long far side and one in the end wall, white chairs, a floor lamp, dark red planks."""
    g, h = ground, 1.75
    wall, trim = K.material('window_table_wall', (.55, .53, .40), .8), K.material('window_table_trim', (.60, .59, .47), .6)
    groove, white = K.material('window_table_groove', (.40, .385, .28), .8), K.material('window_table_chair', (.74, .73, .69), .45)
    seat = K.material('window_table_cushion', (.36, .35, .34), .9)
    lamp = K.material('window_table_lamp', (1., .96, .88), .5, emit=light)
    sky = K.material('window_table_day', (.93, .96, 1.), .3, emit=day)
    slat = K.material('window_table_blind', (.80, .82, .84), .5, emit=.8)
    black, orange = K.material('window_table_black', (.02, .02, .022), .5), K.material('window_table_sofa', (.50, .11, .03), .9)
    print_ = K.material('window_table_pillow', (.70, .69, .66), .9)
    x0, x1, y0, y1 = -.80, 2.6, -2.3, .95
    parts = shell('', x0, x1, y0, y1, h, g, wall, _dark_oak(), 1.3, trim)
    parts += [K.box(f'groove_a{i}', (x, y1-.0012, g+.12), (x+.003, y1-.0002, .20), groove) for i, x in enumerate(np.arange(x0+.09, -.08, .11))]
    parts += [K.box(f'groove_b{i}', (x0+.0002, y, g+.12), (x0+.0012, y+.003, .20), groove) for i, y in enumerate(np.arange(-.30, .92, .11))]
    parts += [K.box('strip_a', (x0+.0202, y1-.018, .2002), (-.16, y1-.0002, .235), trim, .003, 1),
              K.box('strip_b', (x0+.0002, -.30, .2002), (x0+.018, y1-.0002, .235), trim, .003, 1)]
    # The window behind the table and the one in the end wall, each with a blind of slats.
    a, b, c, d = -.06, 1.20, -.02, 1.35
    parts += [K.box('window', (a, y1-.006, c), (b, y1-.0002, d), sky),
              K.box('sill', (a-.08, y1-.060, c-.05), (b+.08, y1-.0002, c-.0004), trim, .004, 1),
              K.box('side_0', (a-.075, y1-.024, c), (a-.0004, y1-.0002, d+.07), trim, .003, 1),
              K.box('side_1', (b+.0004, y1-.024, c), (b+.075, y1-.0002, d+.07), trim, .003, 1)]
    parts += [K.box(f'slat_{i}', (a+.004, y1-.026, z), (b-.004, y1-.0075, z+.003), slat) for i, z in enumerate(np.arange(c+.05, d-.02, .045))]
    p, q = -1.22, -.42
    parts += [K.box('window_2', (x0+.0002, p, -.14), (x0+.006, q, d), sky),
              K.box('sill_2', (x0+.0002, p-.08, -.19), (x0+.060, q+.08, -.1404), trim, .004, 1),
              K.box('side_2', (x0+.0002, p-.075, -.14), (x0+.024, p-.0004, d+.07), trim, .003, 1),
              K.box('side_3', (x0+.0002, q+.0004, -.14), (x0+.024, q+.075, d+.07), trim, .003, 1)]
    parts += [K.box(f'slat_b{i}', (x0+.0075, p+.004, z), (x0+.026, q-.004, z+.003), slat) for i, z in enumerate(np.arange(-.09, d-.02, .045))]
    parts += [K.box('picture', (x0+.0002, -.02, .42), (x0+.020, .33, .80), K.material('window_table_frame', (.36, .37, .35), .3), .003, 1),
              K.box('picture_in', (x0+.0202, .02, .46), (x0+.0212, .29, .76), K.material('window_table_print', (.46, .48, .45), .4))]
    parts += _chair('chair', -.42, .30, 180, g, white, seat)+_chair('chair_2', -.38, -.52, 180, g, white, seat, True)
    parts += [K.box('backpack', (-.62, .14, g+.4556), (-.34, .46, g+.80), black, .07, 4),
              K.box('stripe', (-.3398, .20, g+.52), (-.3385, .215, g+.72), K.material('window_table_green', (.10, .55, .22), .6))]
    parts += [_rod('lamp_pole', [(-.70, .62, g+.03), (-.70, .62, .55), (-.60, .56, .72)], .011, black, 10, (1, 0, 0), .2),
              K.move(K.revolve('lamp_foot', [(0, 0), (.13, 0), (.13, .018), (0, .025)], black, 32), (-.70, .62, g+.0002)),
              K.move(K.revolve('lamp_head',
                               [(0, .16), (.030, .16), (.045, .12), (.100, .06), (.115, 0), (.111, 0), (.096, .058), (.041, .116), (0, .13)],
                               black, 32), (-.50, .50, .60), (12, -20, 0))]
    parts += [K.box('sofa', (-.70, -2.10, g+.02), (.10, -1.24, -.28), orange, .06, 4),
              K.box('sofa_back', (-.78, -2.10, g+.10), (-.56, -1.24, .02), orange, .07, 4),
              K.move(K.box('cushion', (-.05, -.18, -.17), (.05, .18, .17), print_, .045, 3), (-.46, -1.50, -.12), (0, -20, 0))]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.5, -.5), (1.9, -1.2)))]
    return K.cut_up(parts)


def _lattice(path):
    im = Image.new('RGB', (512, 384), (214, 212, 204))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(5)
    for i in range(8):
        for j in range(6):
            x, y = 32+64*i, 32+64*j
            for k in range(5):
                a = r.uniform(0, 6.28)
                d.line([(x, y), (x+26*cos(a), y+26*sin(a))], fill=(70, 62, 52), width=5)
            d.ellipse((x-9, y-9, x+9, y+9), outline=(70, 62, 52), width=5)
    im.save(path)
    return path


def _crumple(name, cx, cy, rx, ry, high, mat, seed, turn=0.):
    """Crumpled paper or cloth: a flat heap with folds, closed below."""
    r = np.random.default_rng(seed)
    n, m = 40, 9
    ph, am = r.uniform(0, 6.28, 6), r.uniform(.5, 1., 6)
    loops = []
    for j in range(m):
        s = 1-j/(m-1+.35)
        loop = []
        for i in range(n):
            a = 2*pi*i/n
            w = 1+.13*am[0]*sin(3*a+ph[0])+.09*am[1]*sin(5*a+ph[1])+.05*am[2]*sin(9*a+ph[2]+3*s)
            z = .0004+high*(1-s**1.7)*(.72+.28*sin(4*a+ph[3]+5*s))
            x, y = rx*w*s*cos(a), ry*w*s*sin(a)
            loop.append((x, y, z if j else .0002))
        loops.append(loop)
    return K.move(K.loft(name, loops, mat), (cx, cy, 0), (0, 0, turn))


@K.model
def round_table_things():
    """What lies fixed on the table round the stapler, in the arm's frame with the table's top at z = 0: a flat white napkin, crumpled napkins with a fork, a black spatula with a steel handle on a remote control, a black pole, bottle caps, papers, a white box with a pattern, two brown paper bags."""
    white, cloth = K.material('window_table_paper', (.84, .85, .87), .9), K.material('window_table_cloth', (.80, .80, .80), .95)
    black, steel = K.material('window_table_nylon', (.045, .048, .055), .5), K.material('window_table_steel', (.60, .59, .57), .3, .85)
    brown, red = K.material('window_table_kraft', (.44, .29, .17), .85), K.material('window_table_red', (.72, .06, .03), .4)
    yellow = K.material('window_table_yellow', (.80, .68, .04), .4)
    parts = [K.extrude('napkin', [(.385, -.460), (.455, -.595), (.565, -.525), (.556, -.462), (.500, -.428), (.440, -.424)], .0002, .0012, white)]
    parts += [_crumple('crumpled', .565, -.350, .095, .056, .034, white, 3, 20),
              _crumple('crumpled_2', .685, -.455, .060, .050, .030, white, 8),
              _crumple('cloth', .930, -.600, .080, .060, .045, cloth, 4, -40)]
    fork = K.box('fork', (-.070, -.004, 0), (.070, .004, .0022), steel, .0008, 1)
    parts.append(K.move(fork, (.605, -.375, .0285), (0, 4, 70)))
    # Remote control under the spatula: blade down on it, handle out to the arm.
    remote = K.box('remote', (-.0225, -.0900, .0002), (.0225, .0900, .0195), black, .004, 2)
    keys = [K.box(f'key_{i}', (-.014+.0105*(i % 3), -.070+.0125*(i//3), .0196),
                  (-.007+.0105*(i % 3), -.063+.0125*(i//3), .0207),
                  K.material('window_table_key', (.28, .28, .29), .6)) for i in range(33)]
    parts += [K.move(o, (.452, -.275, 0), (0, 0, 28-90)) for o in [remote]+keys]
    blade = K.extrude('blade',
                      [(-.048, -.030), (.040, -.040), (.048, -.032), (.048, .032), (.040, .040), (-.048, .030), (-.060, .012), (-.060, -.012)],
                      0, .0045, black, .001, 2)
    parts.append(K.move(blade, (.545, -.300, .0245), (0, 3, 17)))
    parts += [_rod('neck', [(.492, -.316, .0290), (.440, -.334, .0310), (.385, -.352, .0240)], .0050, black, 10, (0, 0, 1), .02),
              _rod('grip', [(.384, -.3525, .0235), (.235, -.410, .0118)], .0110, steel, 14, (0, 0, 1), .03)]
    parts.append(_rod('pole', [(.460, -.195, .0095), (-.020, -.470, .0095)], .0088, black, 14, (0, 0, 1), .05))
    parts += [_rod('cord', [(.462, -.194, .004), (.530, -.150, .004), (.600, -.120, .004), (.640, -.060, .004)], .0024, black, 6, (0, 0, 1), .02),
              K.move(K.revolve('plug', [(0, 0), (.012, 0), (.012, .016), (0, .018)], black, 20), (.655, -.050, .0002))]
    for i, (x, y, m) in enumerate(((.4935, -.657, red), (.537, -.722, yellow), (.565, -.7185, red), (.610, -.665, black), (.585, -.6895, black))):
        cap = [(.0165+(.0008 if k % 2 else 0))*np.array([cos(2*pi*k/40), sin(2*pi*k/40)]) for k in range(40)]
        parts.append(K.move(K.extrude(f'cap_{i}', [tuple(p) for p in cap], 0, .0115, m, .0015, 2), (x, y, .0002)))
    box = K.box('lattice', (-.100, -.075, .0002), (.100, .075, .050),
                K.material('window_table_lattice', rough=.6, image=_lattice(K.TEX/'window_table_lattice.png')), .002, 1)
    parts.append(K.move(K.fit_uv(box, (-.1, -.075), (.1, .075)), (.740, -.610, 0), (0, 0, -40)))
    book = K.box('book', (-.09, -.065, .0002), (.09, .065, .010), K.material('window_table_book', (.48, .62, .66), .4), .001, 1)
    parts.append(K.move(book, (.735, -.360, 0), (0, 0, 60)))
    parts += [K.move(K.box('sheet_0', (-.105, -.148, .0002), (.105, .148, .0012), white), (.560, -.900, 0), (0, 0, 25)),
              K.move(K.box('sheet_1', (-.080, -.130, .0014), (.080, .130, .006), white), (.660, -.860, 0), (0, 0, -20))]
    parts += [K.move(K.box('bag', (-.155, -.080, .0002), (.155, .080, .300), brown, .003, 1), (.815, -.790, 0), (0, 0, 40)),
              K.move(K.box('bag_small', (-.065, -.045, .0002), (.065, .045, .190), brown, .006, 2), (1.030, -.640, 0), (0, 0, 60)),
              K.move(K.box('ticket', (-.040, -.0815, .12), (.030, -.0802, .295), white), (.815, -.790, 0), (0, 0, 40)),
              K.move(K.box('ticket_2', (.060, -.0815, .20), (.125, -.0802, .295), white), (.815, -.790, 0), (0, 0, 40))]
    parts += [K.move(_rod(f'bag_loop_{i}',
                          [(-.06, s*.074, .29), (-.045, s*.070, .36), (0, s*.066, .385), (.045, s*.070, .36), (.06, s*.074, .29)],
                          .0022, white, 6, (0, 1, 0), .03), (.815, -.790, .0106), (0, 0, 40)) for i, s in enumerate((-1,
                          1))]
    return parts


@K.model
def thumb_piano(r=.035):
    """Small thumb piano: a dark round piece of wood with a row of flat steel tongues over a bar."""
    wood, steel = K.material('window_table_walnut', (.24, .11, .05), .5), K.material('window_table_steel', (.60, .59, .57), .3, .85)
    body = K.revolve('body', K.densify([(0, 0), (r-.003, 0), (r, .003), (r, .017), (r-.003, .020), (0, .020)], .005), wood, 48)
    bar = K.box('bar', (-.004, -.020, .0202), (.004, .020, .0250), steel, .001, 1)
    return [body, bar]+[K.box(f'tongue_{i}', (-.012-.001*abs(i-3), -.0185+.0055*i, .0252),
                              (.022-.0022*abs(i-3), -.0145+.0055*i, .0264), steel) for i in range(7)]


def _soap_box(path, side):
    """Orange detergent carton with a dark blue band and a yellow ring; an invented name."""
    w, h = (512, 512) if side == 'front' else (512, 220) if side == 'top' else (220, 512)
    im = Image.new('RGB', (w, h), (232, 70, 12) if side == 'front' else (226, 78, 74))
    d = ImageDraw.Draw(im)
    if side == 'top':
        d.rectangle((0, 150, w, h), fill=(24, 24, 78))
        d.text((150, 175), 'C L E A N   W A S H', fill=(240, 240, 240))
    else:
        d.rectangle((0, 0, w, 70), fill=(24, 24, 78))
        d.rectangle((0, 250, w, 300), fill=(24, 24, 90))
        c, r = (w//2, 260), min(w, 330)*.42
        d.ellipse((c[0]-r, c[1]-r, c[0]+r, c[1]+r), fill=(236, 190, 30))
        d.ellipse((c[0]-r*.72, c[1]-r*.72, c[0]+r*.72, c[1]+r*.72), fill=(240, 110, 20))
        for k in range(4):
            x = c[0]-r*.62+k*r*.33
            d.rectangle((x, c[1]-22, x+r*.2, c[1]+22), fill=(20, 24, 96))
        d.ellipse((w*.04, h*.86, w*.50, h*1.06), fill=(150, 200, 214))
    im.save(path)
    return path


@K.model
def detergent_box(size=(.092, .219, .2195)):
    """Orange carton of washing powder: origin at the foot of one edge, broad side along y."""
    a, b, h = size
    mats = {s: K.material(f'window_table_soap_{s}', rough=.5, image=_soap_box(K.TEX/f'window_table_soap_{s}.png', s)) for s in ('front', 'top', 'side')}
    box = K.extrude('box', K.subdivide([(0, 0), (a, 0), (a, b), (0, b)], .03), 0, h, mats['front'], .0015, 1)
    K.paint(box, mats['top'], lambda c, n: n.z > .7)
    K.paint(box, mats['side'], lambda c, n: abs(n.y) > .7)
    uv, me = box.data.uv_layers.get('UVMap') or box.data.uv_layers.new(name='UVMap'), box.data
    for f in me.polygons:
        n = f.normal
        for k in f.loop_indices:
            x, y, z = me.vertices[me.loops[k].vertex_index].co
            uv.data[k].uv = ((1-y/b, x/a) if abs(n.z) > .7 else (x/a if n.y < 0 else 1-x/a, z/h) if abs(n.y) > .7 else (1-y/b if n.x < 0 else y/b, z/h))
    return [box]


def _yard(path):
    """Behind the panes: leaves, a fence of brown boards, stone slabs."""
    w, h = 1536, 1024
    r = np.random.default_rng(7)
    leaf = T._mix([.10, .20, .07], [.42, .52, .26], T._noise(h, w, (70, 90), 3))
    sky = T._noise(h, w, (16, 22), 11) > .60
    leaf[sky[..., None].repeat(3, 2)] = .86
    y = np.arange(h)[:, None]/h
    x = np.arange(w)
    board = (x//26)
    tone = r.uniform(.7, 1.2, board.max()+1)[board][None, :, None]
    fence = np.array([.30, .20, .13])*tone*(1+.5*(T._noise(h, w, (4, 200), 6)[..., None]-.5))
    fence = np.where(((x % 26) < 2)[None, :, None],
            fence*.4, fence)
    stone = T._mix([.42, .41, .38], [.56, .55, .52], T._noise(h, w, (40, 60), 8))
    rgb = np.where((y < .56)[..., None], leaf, np.where((y < .83)[..., None], fence, stone))
    T._save(path, np.clip(rgb, 0, 1))
    im = Image.open(path)
    d = ImageDraw.Draw(im)
    for cx in (330, 900, 1300):
        d.ellipse((cx-90, 830, cx+90, 880), fill=(196, 200, 196))
        d.rectangle((cx+70, 760, cx+130, 850), fill=(168, 168, 170))
    im.save(path)
    return path


def _dials(path):
    im = Image.new('RGB', (1024, 256), (206, 208, 208))
    d = ImageDraw.Draw(im)
    for cx in (330, 690):
        for k in range(30):
            a = .5+k*5.3/30
            d.line([(cx+62*cos(a), 128+62*sin(a)), (cx+(74 if k % 3 else 84)*cos(a), 128+(74 if k % 3 else 84)*sin(a))],
                                    fill=(70, 72, 80), width=3)
    im.save(path)
    return path


@K.model
def washers(ground=-.93):
    """Two white machines side by side, their tops at z = 0, along v = y (turn the whole by 10 degrees for the arm's frame): on the right (-y) a washer whose control panel is an arch with four steel dials, on the left a dryer with a straight, leaning control panel with a flat top edge and a dial; a lid seam on each."""
    white, seam = K.material('window_table_enamel', (.82, .84, .85), .22), K.material('window_table_seam', (.42, .44, .45), .5)
    steel, dark = K.material('window_table_dial', (.62, .63, .64), .3, .7), K.material('window_table_dark', (.10, .10, .11), .5)
    parts = [K.box('washer', (.203, -.737, ground+.03), (.900, -.047, 0), white, .012, 3),
             K.box('dryer', (.153, -.012, ground+.03), (.900, .674, 0), white, .012, 3)]
    parts += [K.box('foot_0', (.24, -.70, ground), (.88, -.08, ground+.0298), dark), K.box('foot_1', (.19, .02, ground), (.88, .64, ground+.0298), dark)]
    # The washer's panel: an arch along y, leaning back.
    arch = [(-.735, .0002), (-.049, .0002), (-.049, .085), (-.058, .118), (-.085, .145), (-.130, .163), (-.200, .175),
            (-.392, .181), (-.584, .175), (-.654, .163), (-.699, .145), (-.726, .118), (-.735, .085)]
    loops = [[(x+lean*z, y, z) for y, z in arch] for x, lean in ((.695, .20), (.8995, 0.))]
    parts.append(K.loft('panel_washer', loops, white))
    for i, y in enumerate((-.21, -.34, -.47, -.57)):
        k = K.revolve(f'dial_{i}', [(0, 0), (.030, 0), (.029, .006), (.022, .010), (.021, .026), (0, .028)], steel, 28)
        parts.append(K.move(k, (.695+.20*.092-.0004, y, .092), (0, -78.7, 0)))
    # The dryer's panel: straight, leaning, 38 mm flat on top.
    sec = K.densify([(.7655, .0002), (.7765, .165), (.7785, .1770), (.7830, .1845), (.7900, .1870), (.8170, .1870),
                     (.8260, .1840), (.8320, .1740), (.8460, .0002)], .02)
    ends = [(.674, 1.), (.668, 1.), *[(y, 1.) for y in np.linspace(.64, .03, 16)], (.004, 1.), (-.004, .965), (-.0110, .90)]
    parts.append(K.loft('panel_dryer', [[(x, y, z*s) for x, z in sec] for y, s in ends], white))
    face = K.box('scale', (0, -.27, 0), (.0006, .27, .13), K.material('window_table_scale', rough=.35, image=_dials(K.TEX/'window_table_dials.png')))
    K.fit_uv(face, (-.27, 0), (.27, .13), (1, 2), flip=True)
    lean = np.degrees(np.arctan2(.011, .165))
    parts.append(K.move(face, (.7665-.0004, .33, .020), (0, lean, 0)))
    for i, y in enumerate((.234, .423)):
        k = K.revolve(f'timer_{i}', [(0, 0), (.026, 0), (.026, .004), (.019, .007), (.018, .020), (0, .021)], white, 28)
        parts.append(K.move(k, (.7665+.0667*.085-.0010, y, .085), (0, -90+lean, 0)))
    for i, (a, b, c, d) in enumerate(((.245, -.69, .66, -.095), (.195, .035, .735, .63))):
        parts += [K.box(f'seam_{i}{j}', p, q, seam) for j, (p, q) in enumerate((((a, b, .0002), (a+.003, d, .0008)),
                ((c, b, .0002), (c+.003, d, .0008)), ((a+.0032, b, .0002), (c-.0002, b+.003, .0008)),
                ((a+.0032, d-.003, .0002), (c-.0002, d, .0008))))]
    return K.cut_up(parts)


@K.model
def window_laundry_room(ground=-.93, light=10., day=.75):
    """Laundry corner, turned like washers: old white windows of many panes over the machines and to their right, a yard with a fence behind them, a cream wall on the left."""
    g, h = ground, 1.6
    wall, frame = K.material('window_table_cream', (.74, .73, .64), .85), K.material('window_table_window', (.80, .81, .78), .5)
    lamp = K.material('window_table_lamp', (1., .96, .88), .5, emit=light)
    yard = K.material('window_table_yard', rough=.9, image=_yard(K.TEX/'window_table_yard.jpg'), emit=day)
    x0, x1, y0, y1 = -2.2, .95, -.86, .72
    parts = shell('', x0, x1, y0, y1, h, g, wall, _dark_oak(), 1.3, wall, ('x1', 'y0'))
    z = .185                                                                       # window sill
    parts += [K.box('under_x', (x1, y0-.1, g), (x1+.1, y1+.1, z), frame),
              K.box('sill_x', (x1-.055, y0+.0002, z+.0002), (x1+.06, y1-.0002, z+.030), frame, .006, 2),
              K.box('under_y', (-.62, y0-.1, g), (x1-.0002, y0, z), frame),
              K.box('sill_y', (.42, y0-.06, z+.0002), (x1-.0554, y0+.055, z+.030), frame, .006, 2),
              K.box('wall_y', (x0-.1, y0-.1, g), (-.6202, y0, h), wall),
              K.box('door', (-.6198, y0-.05, z+.0002), (.4196, y0-.01, h), frame),
              K.box('door_in', (-.50, y0-.0098, .30), (.30, y0-.004, 1.3), wall, .002, 1)]
    top = 1.45
    for i, y in enumerate((-.83, -.36, .16, .70)):
        parts.append(K.box(f'post_{i}', (x1-.01, y-.030, z+.0304), (x1+.045, y+.030, top), frame, .003, 1))
    for i, (a, b) in enumerate(((-.80, -.39), (-.33, .13), (.19, .67))):
        parts += [K.box(f'rail_{i}', (x1, a+.0002, z+.0304), (x1+.035, b-.0002, z+.070), frame, .003, 1),
                  K.box(f'bar_{i}', (x1+.008, (a+b)/2-.009, z+.0704), (x1+.028, (a+b)/2+.009, top), frame)]
        parts += [K.box(f'cross_{i}{j}{s}', (x1+.010, (a if s else (a+b)/2+.0092), c),
                        (x1+.026, ((a+b)/2-.0092 if s else b), c+.018),
                        frame) for j, c in enumerate((.62, 1.02)) for s in (0, 1)]
    for i, x in enumerate((.45, .86)):
        parts.append(K.box(f'post_y{i}', (x-.030, y0-.045, z+.0304), (x+.030, y0+.01, top), frame, .003, 1))
    parts += [K.box('rail_y', (.4802, y0-.035, z+.0304), (.8298, y0, z+.070), frame, .003, 1),
              K.box('bar_y', (.646, y0-.028, z+.0704), (.664, y0-.008, top), frame),
              K.box('head_x', (x1-.01, y0-.1, top+.0002), (x1+.1, y1+.1, h), frame),
              K.box('head_y', (.4198, y0-.1, top+.0002), (x1-.0102, y0, h), frame)]
    out = K.box('yard', (x1+.60, y0-1.2, -.55), (x1+.62, y1+.9, 1.75), yard)
    K.fit_uv(out, (y0-1.2, -.55), (y1+.9, 1.75), (1, 2), flip=True)
    out2 = K.box('yard_2', (-.3, y0-.72, -.55), (x1+.55, y0-.70, 1.75), yard)
    K.fit_uv(out2, (-1.4, -.55), (x1+.55, 1.75), (0, 2))
    parts += [out, out2, K.box('switch', (.33, y0-.0038, .28), (.40, y0+.012, .39), K.material('window_table_switch', (.84, .82, .72), .4), .003, 1)]
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((.1, .1), (-1.2, -.1)))]
    return K.cut_up(parts)


@K.model
def board_holder():
    """Thin white board that lies over the gap between the machines and a black clamp on it with a post at each end, in the arm's frame with the tops at z = 0. Fixed."""
    white, black = K.material('window_table_sheet', (.80, .82, .84), .3), K.material('window_table_clamp', (.022, .022, .025), .4)
    steel = K.material('window_table_steel', (.60, .59, .57), .3, .85)
    parts = [K.extrude('board', [(.240, .115), (.270, -.075), (.560, -.025), (.500, .180)], .0012, .0085, white, .001, 1)]
    hold = [K.box('clamp', (-.085, -.032, 0), (.085, .032, .018), black, .004, 2),
            K.box('post_0', (-.080, -.022, .0182), (-.052, .022, .048), black, .005, 2),
            K.box('post_1', (.052, -.022, .0182), (.080, .022, .048), black, .005, 2),
            K.box('rod', (-.0518, -.004, .024), (.0518, .004, .032), steel, .002, 1)]
    return parts+[K.move(p, (.400, .130, .0087), (0, 0, 8)) for p in hold]


@K.model
def laundry_things():
    """Fixed small things on the machines, in the arm's frame with the tops at z = 0: a steel spoon, a yellow knife of plastic, a small orange carton, a clear bag as a pale lump, a steel bowl."""
    yellow, orange = K.material('window_table_lime', (.78, .80, .06), .4), K.material('window_table_carton', (.86, .40, .06), .5)
    pale, steel = K.material('window_table_film', (.70, .72, .74), .25), K.material('window_table_steel', (.60, .59, .57), .3, .85)
    knife = K.extrude('knife',
                      [(-.080, -.008), (-.010, -.009), (.030, -.010), (.072, -.006), (.082, .004), (.030, .009), (-.080, .008), (-.086, 0)],
                      .0004, .0060, yellow, .002, 2)
    parts = [K.move(knife, (.555, -.220, 0), (0, 0, -92))]
    parts += [K.move(K.box('carton', (-.028, -.040, .0002), (.028, .040, .105), orange, .002, 1), (.275, .500, 0), (0, 0, 10)),
              _crumple('bag', .680, -.330, .065, .085, .055, pale, 6)]
    bowl = K.revolve('steel_bowl', [(0, .0004), (.028, .0004), (.045, .012), (.056, .034), (.058, .046), (.0565, .046),
                                    (.0545, .035), (.0435, .0135), (.027, .0022), (0, .0022)], steel, 48)
    parts.append(K.move(bowl, (.700, -.505, 0)))
    return parts


@K.model
def mug_down(r=.0350, top=.0265, height=.085, rgb=(.13, .42, .06), band=(.62, .10, .32)):
    """Cup of plastic, tapered, standing upside down on its rim: the rim at z = 0, the closed foot up; a coloured band at the rim."""
    m = K.material(f'window_table_cup_{rgb[0]:.2f}', rgb, .4)
    side = lambda z: r+(top-r)*z/height
    out = K.densify([(r, .0004), (side(height-.004), height-.004), (top-.003, height)], .0045)
    inn = K.densify([(side(height-.006)-.0026, height-.006), (r-.0026, .0004)], .0045)
    c = K.revolve('cup', [(0, height)]+out[::-1]+[(r-.0006, 0), (r-.0020, 0)]+inn[::-1]+[(0, height-.0035)], m, 48)
    K.paint(c, K.material(f'window_table_band_{band[0]:.2f}', band, .4), lambda c, n: c.z < .013)
    return [c]


def _herb(path, rgb, dot):
    n = 512
    base = np.array(rgb)*(.55+.9*T._noise(n, n, (60, 26), 4)[..., None])
    T._save(path, np.clip(base, 0, 1))
    if dot:
        im = Image.open(path).convert('RGB')
        d = ImageDraw.Draw(im)
        d.ellipse((186, 120, 326, 420), fill=(18, 18, 20))
        d.text((222, 250), 'B A Y',
                  fill=(220, 220, 220))
        d.text((214, 272), 'L E A V E S', fill=(220, 220, 220))
        im.save(path)
    return path


@K.model
def herb_jar(r=.0225, body=.0205, height=.100, cap=.021, rgb=(.42, .33, .16), lid=(.62, .62, .61), steel=True, dot=True):
    """Glass jar full of dry leaves with a screw cap wider than the glass; standing on z = 0. Glass and leaves are drawn as one solid body; points every 4.5 mm on the cap, where it is held."""
    fill = K.material(f'window_table_herb_{rgb[0]:.2f}', rough=.18, image=_herb(K.TEX/f'window_table_herb_{int(100*rgb[0])}.png', rgb, dot))
    lidm = K.material(f'window_table_lid_{lid[0]:.2f}', lid, .3 if steel else .45, .85 if steel else 0.)
    glass = K.revolve('glass', [(0, .0006), (body-.004, .0006), (body-.002, 0),
                                (body, .0022)]+K.densify([(body, .008), (body, height-cap-.003)],
                                .010)+[(body-.0018, height-cap), (0, height-cap)], fill, 48)
    top = K.revolve('cap', [(0, height-cap+.0002),
                            (r-.0008, height-cap+.0002)]+K.densify([(r, height-cap+.0010), (r, height-.0012)],
                            .0045)+[(r-.0010, height), (0, height)], lidm, 48)
    return [glass, top]


@K.model
def cup_carton(size=(.107, .200, .102), hole=.0445, at=(-.0480, .0520), floor=.0160):
    """Brown carton that holds two cups: a block with two round holes in its top, long side along y, origin under its middle."""
    a, b, h = size
    kraft = K.material('window_table_board', (.36, .27, .19), .9)
    body = K.box('carton', (-a/2, -b/2, 0), (a/2, b/2, h), kraft, .002, 1)
    for i, y in enumerate(at):
        K.cut(body, K.move(K.revolve(f'hole_{i}', [(0, floor), (hole, floor)]+[(hole, z) for z in np.linspace(floor+.012, h+.01, 7)]+[(0, h+.01)], kraft, 40),
                           (0, y, 0)))
    return [body]


@K.model
def cutting_board(size=(.407, .276), thick=.008):
    """White plastic cutting board with a shallow groove round it, long side along x, origin under its middle."""
    a, b = size[0]/2, size[1]/2
    white = K.material('window_table_poly', (.84, .85, .85), .45)
    body = K.extrude('board', K.rounded_rect((-a, -b), (a, b), .014, 5), 0, thick, white, .002, 2)
    ring = K.extrude('ring', K.rounded_rect((-a+.018, -b+.018), (a-.018, b-.018), .010, 5), thick-.0012, thick+.01, white)
    K.cut(ring, K.extrude('in', K.rounded_rect((-a+.026, -b+.026), (a-.026, b-.026), .008, 5), thick-.01, thick+.02, white))
    return K.cut_up([K.cut(body, ring)], .1)


@K.model
def spice_shelves(cup=True):
    """On the wall behind the gas range, in the frame of white_gas_range: cream boards, two rows of steel shelves with spice jars, a light switch; beside the range on the right a brown paper bag."""
    cream, groove = K.material('tripod_cream', (.72, .69, .55), .7), K.material('tripod_groove', (.45, .43, .33), .8)
    steel = K.material('window_table_steel', (.60, .59, .57), .3, .85)
    lid, black = K.material('window_table_lid', (.55, .55, .54), .35, .8), K.material('window_table_black', (.02, .02, .022), .5)
    x = .3155
    parts = [K.box('boards', (x-.008, -.420, .1955), (x, .419, 1.10), cream), K.box('rail', (x-.022, -.420, .215), (x-.0082, .419, .275), cream, .002, 1)]
    parts += [K.box(f'line_{i}', (x-.0092, y, .2752), (x-.0082, y+.003, 1.10), groove) for i, y in enumerate(np.arange(-.36, .41, .085))]
    r = np.random.default_rng(2)
    for j, z in enumerate((.505, .700)):
        for i, (a, b) in enumerate(((-.385, -.055), (-.045, .285))):
            parts += [K.box(f'shelf_{j}{i}', (x-.085, a, z), (x-.0094, b, z+.004), steel), K.box(f'lip_{j}{i}', (x-.087, a, z), (x-.0852, b, z+.038), steel)]
            for k, y in enumerate(np.arange(a+.030, b-.02, .052)):
                if r.uniform() < .8:
                    c = np.array([.45, .32, .16])*r.uniform(.5, 1.5)
                    m = K.material(f'window_table_spice_{(j*8+i*4+k) % 5}', tuple(np.clip(c, 0, 1)), .3)
                    parts += [K.move(K.revolve(f'spice_{j}{i}{k}', [(0, 0), (.020, 0), (.020, .070), (0, .070)], m, 18), (x-.048, y, z+.0042)),
                              K.move(K.revolve(f'lid_{j}{i}{k}', [(0, .0702), (.0215, .0702), (.0215, .092), (0, .092)], lid, 18), (x-.048, y, z+.0042))]
    parts += [K.box('switch', (x-.0125, -.245, .315), (x-.0082, -.180, .420), K.material('window_table_switch', (.84, .82, .72), .4), .0015, 1),
              K.box('switch_in', (x-.021, -.217, .355), (x-.0127, -.208, .375), K.material('window_table_switch', (.84, .82, .72), .4))]
    bag = K.material('window_table_kraft', (.44, .29, .17), .85)
    parts.append(K.box('bag', (-.12, -.56, -.62), (.16, -.33, -.10), bag, .01, 1))
    return K.cut_up(parts)


def _dots(path):
    im = Image.new('RGB', (1024, 384), (222, 214, 176))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(4)
    for _ in range(170):
        x, y, a = r.integers(0, 1024), r.integers(10, 374), r.uniform(0, 3)
        c = [(150, 120, 30), (40, 60, 40), (90, 110, 110), (190, 160, 60), (30, 34, 40)][r.integers(5)]
        s = r.uniform(6, 13)
        d.polygon([(x+s*cos(a+k)*(1 if k % 2 else .6), y+1.2*s*sin(a+k)) for k in (0, 1.2, 2.5, 3.9, 5.1)], fill=c)
    im.save(path)
    return path


@K.model
def dotted_cup(rim=.0435, foot=.0290, height=.120):
    """Paper cup with a pattern of chips, standing; fixed things only."""
    m, white = K.material('window_table_chips', rough=.6, image=_dots(K.TEX/'window_table_chips.png')), K.material('window_table_paper', (.84, .85, .87), .9)
    c = K.revolve('cup', [(0, .003), (foot-.002, .003), (foot-.001, 0), (foot, .001), (rim, height-.004),
                          (rim+.0015, height-.002), (rim, height), (rim-.0018, height-.002), (foot-.0015, .006),
                          (0, .006)], m, 48)
    K.paint(c, white, lambda q, n: q.z > height-.004 or n.x*q.x+n.y*q.y < 0)
    return [c]


@K.model
def two_handle_cup(r=.0500, foot=.0365, height=.0650, wall=.0046, thick=.0112, rgb=(.16, .52, .62)):
    """Light blue cup of thick plastic with two flat handles, along +y and -y, each a plate with a round hole, its top level with the rim. Points every 4.5 mm on the wall and round the handles, where it is held."""
    m = K.material(f'window_table_cup_blue_{rgb[0]:.2f}', rgb, .32)
    side = lambda z: foot+(r-foot)*(z/height)**.72
    zs = np.linspace(.006, height-.0014, 14)
    out = [(foot-.0035, .0004), (foot-.0008, .0022)]+[(side(z), z) for z in zs]
    inn = [(side(z)-wall, z) for z in zs[::-1] if z > .008]
    cup = K.revolve('cup', [(0, .0012), (foot-.008, .0012), (foot-.0065, 0), (foot-.0045, 0)]+out+[(r-.0012, height),
                            (r-wall+.0012, height)]+inn+[(foot-wall-.004, .0050), (0, .0048)], m, 64)
    line = K.densify([(.0475, height-.0015), (.0405, .0245), (.0520, .0250), (.0640, .0290), (.0740, .0370), (.0800, .0480),
                      (.0810, height-.0040), (.0795, height-.0015), (.0475, height-.0015)], .0045)[:-1]
    for i in (0, 1):
        h = K.extrude(f'handle_{i}', line, -thick/2, thick/2, m, axes='yzx')
        K.cut(h, K.move(K.revolve(f'eye_{i}', [(0, -.02), (.0115, -.02), (.0115, .02), (0, .02)], m, 20), (0, .0640, .0480), (0, 90, 0)))
        cup = K.join(cup, K.move(h, rot=(0, 0, 180*i)))
    return [cup]


@K.model
def clay_bowl(r=.0700, foot=.0330, height=.0620, wall=.0042):
    """Pale grey-brown bowl with a round side, empty."""
    m = K.material('window_table_clay', (.50, .47, .42), .4)
    u = np.linspace(.12, pi/2, 14)
    out = [(foot+(r-foot)*sin(t)**.9, height*(1-cos(t))) for t in u]
    out = K.densify([(foot-.002, .0004)]+out[:-1]+[(r, height-.0014)], .0045)
    inn = [(x-wall, max(z+wall*.6, .0052)) for x, z in out[::-1][1:] if x > foot+.004]
    return [K.revolve('bowl', [(0, .0014), (foot-.007, .0014), (foot-.006, 0), (foot-.004, 0)]+out+[(r-.0010, height),
                               (r-wall+.0010, height)]+inn+[(foot-.006, .0050), (0, .0048)], m, 56)]


@K.model
def gas_lighter():
    """Long gas lighter for stoves, lying along x: a bright green handle of 165 mm with a black trigger, then a black tube of 145 mm; the end of the handle at 0."""
    green, black = K.material('window_table_lighter', (.16, .52, .10), .35), K.material('window_table_black', (.02, .02, .022), .5)
    label = K.material('window_table_paper', (.84, .85, .87), .9)
    xs = list(np.linspace(.002, .163, 34))
    half = lambda x: np.interp(x, (0, .006, .03, .10, .118, .15, .165), (.008, .0125, .0145, .0135, .0100, .0110, .0080))
    body = _tunnel('handle', xs, half, lambda x: .0002, lambda x: np.interp(x, (0, .006, .15, .165), (.013, .019, .0185, .016)), green, .0045, .004)
    tube = K.move(K.revolve('tube', [(0, 0), (.0062, 0), (.0062, .143), (.0055, .1445), (0, .1445)], black, 18), (.1634, 0, .0095), (0, 90, 0))
    return [body, tube, K.box('trigger', (.104, -.0135, .005), (.120, -.0104, .013), black, .001, 1),
            K.box('label', (.025, -.008, .0191), (.085, .008, .0197), label)]


@K.model
def window_kitchen_things(oven=True):
    """Fixed things on the tiled counter, in the frame of tiled_kitchen: a big pale tub with a green lid, a green cloth in a heap, a white and a steel bottle. oven: as they stand beside the toaster oven."""
    tub, lid = K.material('window_table_tub', (.72, .72, .66), .3), K.material('window_table_lid_green', (.34, .43, .34), .35)
    cloth, white = K.material('window_table_cloth_green', (.16, .36, .17), .95), K.material('window_table_paper', (.84, .85, .87), .9)
    steel, label = K.material('window_table_steel', (.60, .59, .57), .3, .85), K.material('window_table_tub_label', (.80, .74, .66), .5)
    u, v = (.345, -.345) if oven else (.370, -.275)
    T_ = lambda s, z: [(u+s*x, v+s*y, z) for x, y in K.rounded_rect((-.110, -.160), (.110, .160), .07, 6)]
    parts = [K.loft('tub', [T_(.86, .0002), T_(.89, .004), T_(1., .165)], tub),
             K.loft('lid', [T_(1.05, .1652), T_(1.07, .172), T_(1.07, .186), T_(.95, .205), T_(.70, .214)], lid),
             K.box('tub_label', (u-.1105, v-.075, .045), (u-.1062, v+.075, .125), label, .002, 1)]
    x, y = (-.022, -.330) if oven else (.040, -.310)
    parts += [_crumple('cloth', x, y, .085, .065, .050, cloth, 12, 30)]
    x, y = (.115, -.640) if oven else (.290, -.545)
    parts.append(K.move(K.revolve('bottle',
                                  [(0, .0002), (.040, .0002), (.043, .004), (.043, .150), (.030, .172), (.016, .182), (.016, .205), (0, .207)],
                                  white, 36), (x, y, 0)))
    parts.append(K.move(K.revolve('can', [(0, .0002), (.026, .0002), (.029, .004), (.029, .130), (.022, .145), (.018, .165), (0, .167)], steel, 32),
                        (.020, -.560, 0)))
    return parts


def _birds(path):
    im = Image.new('RGB', (128, 384), (150, 165, 205))
    d = ImageDraw.Draw(im)
    for i, y in enumerate((60, 140, 220, 300)):
        d.polygon([(40, y), (70, y-18), (90, y), (70, y+14)],
                  fill=((60, 60, 90), (120, 40, 40))[i % 2])
        d.line([(84, y+4), (104, y+20)], fill=(50, 50, 60), width=5)
    im.save(path)
    return path


@K.model
def tiled_kitchen(ground=-.90, light=9., day=3.5):
    """Small old kitchen: a counter of white tiles, 113 mm apart, along v (y here), its top at z = 0, the origin a crossing of its joints one tile behind the front edge, x to the tiled wall behind it, its free end at y = .345; far to the right a sink, a small window with a flowered curtain and white cupboards round the corner, over the counter an open shelf; behind the free end a dining room with a doorway in bright light."""
    from models.rolltop_desk import TILE, _counter_tile, _door, _knob, _paint, _wall_tile
    g, h = ground, 1.55
    tile, wtile, paint = _counter_tile(), _wall_tile(), _paint()
    edge, plaster = K.material('rolltop_tile_edge', (.92, .91, .87), .14), K.material('window_table_grey_wall', (.58, .57, .53), .85)
    chrome = K.material('rolltop_chrome', (.72, .72, .73), .18, .9)
    floor, lamp = K.material('window_table_vinyl', (.62, .60, .56), .4), K.material('window_table_lamp', (1., .96, .88), .5, emit=light)
    sky = K.material('window_table_day', (.93, .96, 1.), .3, emit=day)
    wood, black = K.material('window_table_chair_wood', (.52, .30, .09), .45), K.material('window_table_black', (.02, .02, .022), .5)
    W, E, F = .500, .300, -.112                                                       # wall, last joint before the free end, joint before the front edge
    top = K.box('counter', (F, -2.10, -.040), (W-.0002, E, 0), tile)
    K.box_uv(top, TILE)
    parts = [top, K.extrude('front_edge',
                            [(F-.045, -.045), (F-.0002, -.045), (F-.0002, 0), (F-.020, 0), (F-.036, -.005), (F-.044, -.016)],
                            -1.55, E+.045, edge, axes='xzy'), K.extrude('end_edge',
                            [(E+.0002, -.045), (E+.045, -.045), (E+.044, -.016), (E+.036, -.005), (E+.020, 0), (E+.0002, 0)],
                            F+.0002, W-.0002, edge, axes='yzx')]
    parts += [K.box('base', (F-.010, -1.50, g+.10), (W-.0002, E+.020, -.0452), paint, .002, 1),
              K.box('plinth', (F+.05, -1.50, g), (W-.0002, E, g+.0998), black)]
    for i, y in enumerate((-.10, -.52, -.94)):
        parts += _door(f'drawer_{i}', (F-.030, y, -.205), (F-.0102, y+.40, -.060), paint)+_door(f'door_{i}',
                       (F-.030, y, g+.12), (F-.0102, y+.40, -.220),
                       paint)+[_knob(f'knob_{i}', (F-.0300, y+.20, -.13), 0, chrome)]
    # Tiled wall behind the counter, the shelf over it with plates.
    wall = K.box('wall_tiles', (W, -2.10, .0002), (W+.012, E+.060, .640), wtile)
    K.box_uv(wall, .15)
    parts += [wall, K.box('wall', (W+.0122, -2.10, g), (W+.12, E+.060, h), plaster),
              K.box('wall_end', (W-.02, E+.0602, g), (1.9998, E+.110, h), plaster, .004, 1)]
    parts += [K.box('shelf', (.250, -1.05, .640), (W+.0120, E+.03, .662), paint, .002, 1),
              K.box('cupboard', (.250, -2.05, .600), (W+.0120, -1.0502, h-.01), paint, .003, 1),
              K.box('cupboard_door', (.02, -1.07, .610), (.2498, -1.052, 1.40), paint, .003, 1)]
    clay = K.material('window_table_plates', (.42, .36, .30), .5)
    parts += [K.move(K.revolve(f'plates_{i}', [(0, 0), (.060, 0), (.105, .020), (.105, .075), (0, .075)], clay, 28),
                     (.385, y, .6622)) for i, y in enumerate((-.35, -.65))]
    parts.append(K.box('socket', (W-.006, -.030, .130), (W-.0002, .040, .240), K.material('window_table_switch', (.84, .82, .72), .4), .002, 1))
    # Sink, tap, the corner with cupboards.
    parts += [K.box('sink_rim', (-.09, -1.42, .0002), (.36, -.80, .010), K.material('rolltop_sink', (.95, .94, .91), .12), .004, 2),
              K.box('sink_bowl', (-.05, -1.38, .0102), (.30, -.84, .0110), K.material('rolltop_sink_deep', (.70, .69, .66), .2)),
              K.sweep('tap',
                      K.smooth([(.42, -1.08, .0002), (.42, -1.08, .13), (.40, -1.08, .19), (.32, -1.08, .20), (.27, -1.08, .165)], 5),
                      K.circle(.012, 12), chrome, (0, 1, 0))]
    c = -1.55
    parts += [K.box('cross_top', (-2.0, -2.10, -.040), (F-.0452, c, 0), edge, .004, 1),
              K.box('cross_base', (-2.0, -2.10, g+.0002), (F-.0452, c-.03, -.0402), paint),
              K.box('cross_wall', (-2.0, -2.22, g), (W+.12, -2.1002, h), plaster)]
    face = K.box_uv(K.box('cross_tiles', (-2.0, -2.1000, .0002), (W-.0002, -2.092, .60), wtile), .15)
    parts.append(face)
    for i, x in enumerate((-.62, -1.07, -1.52)):
        parts += [K.box(f'cross_drawer_{i}', (x, c-.0298, -.19), (x+.42, c-.012, -.060), paint, .004, 1),
                  K.box(f'cross_door_{i}', (x, c-.0298, g+.12), (x+.42, c-.012, -.205), paint, .004, 1),
                  K.box(f'upper_door_{i}', (x, -1.7698, .555), (x+.42, -1.752, 1.42), paint, .004, 1),
                  K.box(f'upper_field_{i}', (x+.06, -1.7518, .62), (x+.36, -1.747, 1.36), paint, .002,
                        1), K.move(K.revolve(f'cross_knob_{i}', [(0, 0), (.012, 0), (.010, .018), (0, .020)], chrome, 14),
                        (x+.36, c-.0118, -.125),
                        (-90, 0, 0)), K.move(K.revolve(f'upper_knob_{i}', [(0, 0), (.012, 0), (.010, .018), (0, .020)], chrome, 14),
                        (x+(.38 if i % 2 else .04), -1.7518, .600), (-90, 0, 0))]
    parts.append(K.box('uppers', (-2.0, -2.0918, .550), (-.19, -1.770, 1.43), paint))
    parts += [K.box('window', (.02, -2.0916, .22), (.44, -2.086, .56), sky), K.box('curtain', (.04, -2.0858, .20), (.36, -2.070, .60), K.material('window_table_curtain', rough=.9, image=T._save(K.TEX/'window_table_curtain.jpg', T._mix([.75, .68, .62], [.30, .10, .10], (T._noise(256, 256, (22,
            22), 9) > .55)*1.))), .002, 1)]
    red = K.material('window_table_red', (.72, .06, .03), .4)
    parts += [K.box('red_box', (-.35, -1.66, .0002), (-.27, -1.58, .05), red, .004, 1),
              K.box('kettle', (-.98, -2.02, .0002), (-.80, -1.86, .20), black, .03, 3)]
    # Dining room behind the free end.
    x0, x1, y1 = -2.0, 2.0, 3.0
    parts += [K.box('floor', (x0, -2.22, g-.05), (x1, y1, g-.0002), floor),
              K.box('ceiling', (x0, -2.22, h), (x1, y1, h+.05), paint),
              K.box('end_wall', (x0, y1, g), (x1, y1+.1, h), plaster),
              K.box('side_wall', (x1, E+.11, g), (x1+.1, y1, h), plaster),
              K.box('back_wall', (x0-.1, -2.22, g), (x0, y1, h), plaster),
              K.box('pillar', (-1.35, 1.00, g), (-.95, 2.05, h-.0002), K.material('window_table_pale_wall', (.74, .73, .69), .8))]
    parts += [K.box('doorway', (-.35, y1-.012, g+.0002), (.25, y1-.0002, 1.15), sky),
              K.box('jamb_0', (-.44, y1-.03, g), (-.3502, y1-.0002, 1.24), paint),
              K.box('jamb_1', (.2502, y1-.03, g), (.34, y1-.0002, 1.24), paint),
              K.box('window_2', (-1.0, y1-.012, .05), (-.62, y1-.0002, 1.05), sky),
              K.box('door', (1.35, y1-.03, g), (1.99, y1-.0002, 1.2), paint, .003, 1)]
    pic = K.box('birds', (.58, y1-.016, .02), (.80, y1-.0004, .58), K.material('window_table_birds', rough=.5,
                          image=_birds(K.TEX/'window_table_birds.png')))
    parts.append(K.fit_uv(pic, (.58, .02), (.80, .58),
                          (0, 2)))
    cloth = K.material('window_table_table_cloth', rough=.9, image=T._save(K.TEX/'window_table_table_cloth.jpg',
            T._mix([.62, .66, .58], [.10, .30, .36], (T._noise(512, 512, (18, 18), 5) > .58)*1.)))
    parts += [K.box_uv(K.box('table', (.42, 1.70, -.42), (1.50, 2.50, -.16), cloth, .01, 2), .5),
              K.box('towel_roll', (.95, 1.95, -.1598), (1.05, 2.05, .10), paint, .04, 4),
              K.box('jar', (.70, 2.0, -.1598), (.77, 2.07, .0), black, .02, 3)]
    parts += _chair('chair', .05, 1.75, -90, g, wood, K.material('window_table_seat', (.12, .06, .05), .5))
    parts += [K.box(f'lamp_{i}', (x-.2, y-.2, h-.03), (x+.2, y+.2, h-.0004), lamp, .01, 2) for i, (x, y) in enumerate(((-.55, .3), (-.6, 2.2), (-.9, -1.0)))]
    return K.cut_up(parts)


@K.model
def stain_spray(turn=-46., head=.0085):
    """Blue bottle of stain remover, 27 cm: an oval body, broad side along x, a yellow shoulder, a red collar round the neck, a white trigger head whose nozzle points `turn` degrees off +x.
    Points every 4 mm on collar and neck, where it is held; the head is `head` thick to each side at its lower edge, as far as the jaws reach up, and wider above."""
    blue = K.material('window_table_spray_blue', (.02, .34, .82), .3)
    yellow = K.material('window_table_spray_yellow', (.90, .58, .03), .4)
    white, red = K.material('window_table_spray_white', (.86, .86, .85), .4), K.material('window_table_spray_red', (.80, .07, .03), .35)
    ring = lambda z, a, b, p=2.6: [(x, y, z) for x, y in K.oval(0, 0, a, b, b, p, 56)]
    lines = [(0, .0440, .0245, 2.6), (.004, .0475, .0275, 2.6), (.030, .0485, .0280, 2.6), (.060, .0485, .0280, 2.6),
             (.085, .0465, .0278, 2.6), (.105, .0430, .0275, 2.5), (.120, .0375, .0270, 2.3), (.131, .0325, .0265, 2.1),
             (.1360, .0300, .0262, 2.),
             (.1365, .0312, .0275, 2.), (.150, .0300, .0268, 2.), (.165, .0265, .0250, 2.), (.180, .0235, .0230, 2.),
             (.1905, .0215, .0215, 2.), (.1910, .0190, .0190, 2.)]
    lines += [(.1970, .0185, .0185, 2.), (.1972, .0164, .0164, 2.)]+[(z, .0166, .0166, 2.) for z in np.linspace(.1985,
               .2225, 7)]+[(.2232, .0150, .0150, 2.)]+[(z, .0135, .0135, 2.) for z in np.linspace(.2235, .2335, 4)]
    body = K.loft('spray', [ring(*k) for k in lines], blue)
    K.paint(body, yellow, lambda c, n: .1361 < c.z < .1908)
    K.paint(body, white, lambda c, n: .1908 < c.z < .1971 or c.z > .2230)
    K.paint(body, red, lambda c, n: .1971 < c.z < .2230)
    top = lambda x: float(np.interp(x, (-.040, -.030, -.012, .010, .046), (.2460, .2600, .2700, .2730, .2715)))
    low = lambda x: float(np.interp(x, (-.040, -.022, .046), (.2330, .2340, .2470)))
    loops = []
    for x in np.concatenate([np.linspace(-.040, .046, 23)]):
        a, b, w = low(x), top(x), float(np.interp(x, (-.040, -.020, .046), (.72, 1., .84)))
        h = lambda z: w*float(np.interp(z, (.2330, .2440, .2540, .2660, .2740), (head, head+.0003, .0125, .0120, .0070)))
        zs = np.linspace(a, b, 8)
        loops.append([(x, h(z), z) for z in zs]+[(x, -h(z), z) for z in zs[::-1]])
    cap = K.loft('head', loops, white)
    nozzle = K.move(K.revolve('nozzle', [(0, 0), (.0100, 0), (.0104, .003), (.0092, .013), (.0055, .021), (0, .021)], red, 28), (.0463, 0, .2600), (0, 90, 0))
    lever = K.sweep('trigger', K.smooth([(.030, 0, .2440), (.037, 0, .235), (.045, 0, .222), (.056, 0, .211)], 5),
                    [(.0060*x, .0028*y) for x, y in K.circle(1., 12)], red, (0, 1, 0))
    pieces = [K.move(p, (0, 0, 0), (0, 0, turn)) for p in (cap, nozzle, lever)]
    out = K.join(body, pieces[0])
    # what is printed on it: a pale label with a dark line on one side, small print on the other
    text, dark = K.material('window_table_spray_print', (.70, .80, .92), .5), K.material('window_table_spray_dark', (.03, .05, .16), .5)

    def sticker(name, half, z0, z1, side, mat, lift):
        at = lambda x, z: float(np.interp(z, (.030, .060, .085, .105),
                (.0280, .0280, .0278, .0275)))*(1-(abs(x)/float(np.interp(z, (.030, .060, .085, .105), (.0485, .0485, .0465, .0430))))**2.6)**(1/2.6)
        rows = [[(x, side*(at(x, z)+q), z) for x, q in [(x, .0002+lift) for x in np.linspace(-half, half, 13)]+[(x,
                .0006+lift) for x in np.linspace(half, -half, 13)]] for z in np.linspace(z0, z1, 7)]
        return K.loft(name, rows, mat)
    marks = [sticker('label', .029, .038, .084, -1, white, 0), sticker('name', .021, .060, .071, -1, dark, .0005),
             sticker('brand', .010, .078, .083, -1, blue, .0005), sticker('back', .016, .018, .040, 1, white, 0),
             sticker('lines', .026, .060, .074, 1, text, 0)]
    return [out, pieces[1], pieces[2], *marks]


@K.model
def dark_chest(high=.775, u=(-.152, .330), v=(-.075, .857)):
    """Old chest of drawers of nearly black polished wood; z = 0 is its top. In the frame of the shoe rack that stands on it: x from the front to the back, y along it."""
    wood = K.material('window_table_black_wood', (.105, .034, .020), .18)
    edge = K.material('window_table_black_wood_edge', (.055, .020, .014), .3)
    brass = K.material('window_table_old_brass', (.06, .045, .03), .4, .7)
    (a, b), (c, d) = u, v
    top = K.extrude('top', K.rounded_rect((a, c), (b, d), .030, 6), -.024, 0, wood, .004, 2)
    parts = [K.box('body', (a+.022, c+.020, -high+.085), (b-.008, d-.020, -.0242), edge, .003, 1),
             K.box('plinth', (a+.012, c+.010, -high+.0004), (b-.004, d-.010, -high+.0848), wood, .004, 1)]
    n, z0, z1 = 4, -high+.100, -.045
    for i in range(n):
        lo, hi = z0+(z1-z0)*i/n+.006, z0+(z1-z0)*(i+1)/n-.006
        parts.append(K.box(f'drawer_{i}', (a+.012, c+.045, lo), (a+.0218, d-.045, hi), wood, .003, 1))
        for k, y in enumerate((c+.20, d-.20)):
            z = (lo+hi)/2
            parts.append(K.sweep(f'pull_{i}{k}', K.smooth([(a+.0117, y-.045, z+.012), (a-.006, y-.040, z-.006),
                    (a-.010, y, z-.018), (a-.006, y+.040, z-.006),
                    (a+.0117, y+.045, z+.012)], 4), K.circle(.0032, 8), brass, (1, 0, 0)))
    return [top]+parts


def _slipper(name, at, yaw, m, sole, lining):
    """Grey felt slipper without a heel: the heel at the origin, the toe towards +x."""
    L = .275
    wide = lambda x: float(np.interp(x, (0, .012, .04, .09, .14, .20, .245, .266, .275), (.012, .027, .036, .037, .041, .046, .038, .022, .008)))
    xs = np.concatenate([[0, .004, .012], np.linspace(.025, .25, 20), [.260, .268, .2725, L]])
    ring = lambda z, g: [(x*(1+g/L)-g/2, wide(x)+g, z) for x in xs]+[(x*(1+g/L)-g/2, -wide(x)-g, z) for x in xs[::-1]]
    base = K.loft(name+'_sole', [ring(0, 0), ring(.004, .001), ring(.022, .001), ring(.0245, 0)], sole)
    tall = lambda x: float(np.interp(x, (0, .03, .09, .125, .155, .20, .25, .27, L), (.042, .044, .050, .074, .083, .070, .046, .030, .018)))
    loops = []
    for x in np.concatenate([[.004, .010], np.linspace(.02, .26, 30), [.268, .272]]):
        w, h = wide(x)-.0008, tall(x)
        loops.append([(x, w*np.sign(np.cos(t))*abs(np.cos(t))**.55, .0247+h*np.sin(t)**.75) for t in np.linspace(0, pi, 17)])
    upper = K.loft(name, loops, m)
    hole = []
    for z in np.linspace(.036, .125, 8):
        g = np.linspace(.012, .150, 20)
        half = lambda x: max(wide(x)-.0095, .001)*max(0., 1-((x-.081)/.0695)**6)**.5+.0005
        hole.append([(x, half(x), z) for x in g]+[(x, -half(x), z) for x in g[::-1]])
    upper = K.cut(upper, K.loft('opening', hole, lining))
    return [K.move(p, at, (0, 0, yaw)) for p in (base, upper)]


@K.model
def shoe_rack_things():
    """What stands on the shoe rack on the chest and is not touched, in the rack's frame: two grey slippers, a green pen, a white paper bag, an empty bottle; a wooden hanger hooked on the upper rail."""
    from models.shoe_rack import HOOP, LOW, TOP
    felt, sole = K.material('window_table_felt', (.30, .30, .34), .95), K.material('window_table_felt_sole', (.035, .035, .035), .8)
    lining = K.material('window_table_felt_in', (.10, .10, .11), .95)
    green, paper = K.material('window_table_pen', (.03, .42, .20), .4), K.material('window_table_bag', (.80, .80, .80), .9)
    clear, red = K.material('window_table_clear', (.52, .55, .62), .12), K.material('window_table_red_band', (.62, .06, .06), .4)
    white = K.material('window_table_white', (.85, .85, .85), .4)
    wood, steel = K.material('window_table_hanger', (.17, .045, .028), .25), K.material('window_table_steel', (.60, .59, .57), .3, .85)
    up, lo = TOP+.0034, LOW+.0070
    parts = _slipper('slipper_up', (.006, .075, up), 2, felt, sole, lining)+_slipper('slipper_low', (-.050, .245, lo), -22, felt, sole, lining)
    pen = [K.revolve('pen', [(0, 0), (.0095, 0), (.0100, .002), (.0100, .088), (0, .088)], green, 24),
           K.revolve('pen_cap', [(0, .0882), (.0112, .0882), (.0112, .128), (.0095, .131), (0, .131)], green, 24)]
    parts += [K.move(p, (.185, .235, up+.0114), (0, -90, -6)) for p in pen]
    bag = K.loft('bag', [[(.140+a*cos(t)*(1+.10*sin(3*t+z*60)), .690+b*sin(t)*(1+.08*cos(4*t)),
                           up+z) for t in np.linspace(0, 2*pi, 44, endpoint=False)] for a, b, z in ((.085, .070, 0), (.100,
                           .080, .004), (.096, .074, .020), (.078, .052, .045), (.046, .026, .066), (.012, .008,
                           .074))], paper)
    parts.append(bag)
    r, ribs = .0420, []
    for i in range(14):
        ribs.append((r-(.0014 if i % 2 else 0), .014+.008*i))
    bottle = [K.revolve('bottle', [(0, .003), (r*.7, 0), (r*.95, .003)]+ribs+[(r, .126), (r, .200), (r*.96, .206),
                                   (r*.85, .235), (r*.50, .268), (.0135, .278), (.0135, .284),
                                   (0, .284)], clear, 48), K.revolve('bottle_cap', [(0, .2842), (.0150, .2842),
                                   (.0150, .302), (.0135, .304), (0, .304)], white, 32)]
    bottle += [K.revolve(f'band_{i}', [(r+.0002, z), (r+.0008, z), (r+.0008, z+.006), (r+.0002, z+.006)], red, 48) for i, z in enumerate((.128, .165, .190))]
    parts += [K.move(p, (.090, .150, lo+r+.0010), (90, 0, 8)) for p in bottle]
    # the hanger: its hook over the front rail, one shoulder towards the arm, the other one behind and down
    top, tip, end = np.array([-.019, .589, .236]), np.array([-.112, .578, .180]), np.array([.050, .742, .016])
    for i, way in enumerate(([(-.068, .584, .224), tip], [(-.025, .612, .150), (-.004, .676, .078), end])):
        parts.append(K.sweep(f'shoulder_{i}', K.smooth([tuple(top+(0, 0, -.004)), *map(tuple, way)], 8),
                             K.oval(0, 0, .0075, .0135, .0135, 2.4, 20), wood, (0, 1, 0)))
    parts.append(K.sweep('cross_bar', [(-.101, .590, .168), (-.040, .660, .098), (.018, .722, .034)], K.circle(.0055, 12), wood, (0, 0, 1)))
    hook = [tuple(top+(0, 0, .004)), (-.0165, .589, TOP-.035), (-.0125, .589, TOP), (-.0060, .589, TOP+.0100),
            (.0040, .589, TOP+.0110), (.0115, .589, TOP+.0040)]
    parts.append(K.sweep('hook', K.smooth(hook, 6), K.circle(.0018, 10), steel, (0, 1, 0)))
    return parts


def _quilt(path):
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    rgb = np.ones((n, n, 3))*np.array([.80, .78, .72])
    d = np.random.default_rng(6)
    for _ in range(26):
        a, b, r = d.random(), d.random(), d.uniform(.035, .075)
        c = np.array([(.62, .42, .44), (.50, .54, .50), (.56, .52, .60), (.60, .62, .52)][d.integers(4)])
        q = np.hypot((x-a+.5) % 1-.5, (y-b+.5) % 1-.5)/r+.18*T._noise(n, n, (24, 24), 3)
        k = np.clip((1.06-q)*9, 0, 1)*(.55+.35*np.sin(q*9))
        rgb = rgb*(1-k[..., None])+c*k[..., None]
    return T._save(path, rgb*(.92+.12*T._noise(n, n, (60, 60), 8)[..., None]))


@K.model
def chest_bedroom(ground=-.795):
    """Bedroom round the dark chest, in the chest's frame without its slope: a wall close to the chest's end, folding doors with slats further on, a passage into a blue room, a bed with a flowered
    cover under a bright window, a picture in a gilt frame."""
    g, h = ground, 1.75
    wall, carpet = K.material('window_table_bed_wall', (.62, .60, .55), .9), K.material('window_table_bed_carpet', (.30, .24, .18), .95)
    trim = K.material('window_table_bed_trim', (.80, .80, .78), .5)
    blue = K.material('window_table_blue_room', (.20, .27, .52), .8, emit=.25)
    dark = K.material('window_table_dark_room', (.05, .055, .08), .9)
    lamp = K.material('window_table_bed_lamp', (1., .97, .92), .5, emit=8.)
    sky = K.material('window_table_bed_window', (.95, .97, 1.), .4, emit=5.)
    gilt, art = K.material('window_table_gilt', (.42, .26, .08), .4, .3), K.material('window_table_art', (.22, .28, .26), .7)
    tan = K.material('window_table_headboard', (.62, .42, .24), .5)
    quilt = K.material('window_table_quilt', rough=.95, image=_quilt(K.TEX/'window_table_quilt.jpg'))
    x0, x1, x2, y0, y1 = -2.2, 1.11, 2.9, -.265, 2.70
    parts = [K.box('floor', (x0, y0-.1, g-.06), (x2, y1+.1, g-.0003), carpet), K.box('ceiling', (x0, y0-.1, h), (x2, y1+.1, h+.06), trim),
             K.box('wall_right', (x0, y0-.1, g), (1.20, y0, h-.0003), wall), K.box('wall_step', (1.2003, y0-.1, g), (1.30, .080, h-.0003), wall),
             K.box('wall_far', (x1, .815, g), (x1+.10, y1, h-.0003), wall),
             K.box('wall_window', (x0, y1+.0003, g), (x2, y1+.1, h-.0003), wall),
             K.box('wall_back', (x0-.1, y0-.1, g), (x0-.0003, y1+.1, h-.0003), wall),
             K.box('hall_back', (x2+.0003, y0-.1, g), (x2+.1, y1+.1, h-.0003), blue),
             K.box('hall_side', (x1+.1003, 1.60, g), (x2, 1.70, h-.0003), blue),
             K.box('closet', (1.3003, -.06, g), (x2, -.02, h-.0003), dark),
             K.box('jamb', (x1-.012, .755, g), (x1+.112, .8147, 1.45), trim, .003, 1),
             K.box('skirting', (x0, y0+.0003, g), (1.1997, y0+.014, g+.10), trim, .003, 1),
             K.box('switch', (1.1935, -.13, .33), (1.2000, -.06, .45), trim, .002, 1)]
    slat = trim
    for i, x in enumerate((1.36, 1.76, 2.20)):              # folding doors with slats
        w = .37
        parts += [K.box(f'stile_{i}{k}', (x+a, .000, g+.02), (x+a+.045, .030, 1.35), slat, .002, 1) for k, a in enumerate((0, w-.045))]
        parts += [K.box(f'door_rail_{i}{k}', (x+.0453, .002, z), (x+w-.0453, .028, z+.09), slat, .002, 1) for k, z in enumerate((g+.02, -.02, 1.26))]
        parts += [K.move(K.box(f'slat_{i}{k}', (x+.0456, -.016, -.003), (x+w-.0456, .016, .003), slat), (0, .015, z),
                         (38, 0, 0)) for k, z in enumerate([*np.arange(g+.135, -.035, .036), *np.arange(.090, 1.245, .036)])]
    cover = K.box_uv(K.box('bed', (-.62, 1.32, g+.0004), (.98, 2.62, -.235), quilt, .05, 4), .70)
    pillow = K.box_uv(K.box('pillow', (.42, 1.55, -.2345), (.92, 2.30, -.08), quilt, .06, 4), .55)
    parts += [cover, pillow, K.box('headboard', (.985, 1.30, g+.0004), (1.025, 2.64, .10), tan, .01, 2),
              K.box('nightstand', (.20, 2.6300, g+.0004), (.55, 2.6900, .12), trim, .004, 1)]
    parts += [K.box('window', (-1.15, y1-.012, .06), (.10, y1, 1.35), sky), K.box('sill', (-1.22, y1-.05, .0), (.17, y1, .0597), trim, .004, 1)]
    parts += [K.box('frame', (x1-.030, .88, .33), (x1-.0003, 1.29, .92), gilt, .008, 2), K.box('picture', (x1-.0315, .95, .40), (x1-.0303, 1.22, .85), art)]
    parts += [K.box('stool', (.86, .05, g+.0004), (1.09, .16, -.30), trim, .01, 2)]
    parts += [K.box(f'lamp_{i}', (x-.25, y-.25, h-.03), (x+.25, y+.25, h-.0005), lamp) for i, (x, y) in enumerate(((-.35, .35), (-.6, 1.7)))]
    return K.cut_up(parts)
