"""White kitchen with a wooden island, DROID TRI recordings 52ca9b6a of 22 January 2024, 15h-2x: a toy crocodile, building blocks, a toy truck. Measured in the arm's frame: z = 0 is where the arm stands."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import _strips

Z, FLOOR, TOP = .0145, -.905, 1.50                      # island top, floor, ceiling


def _butcher(path):
    """Pale rubberwood staves with short dark pores."""
    n = 1536
    _strips(path, [.80, .63, .42], [.66, .48, .28], 16, 4, 31, .8)
    from PIL import Image
    rgb = np.asarray(Image.open(path)).astype(float)/255
    pore = np.clip((T._noise(n, n, (420, 34), 2)-.70)*9, 0, 1)
    return T._save(path, rgb*(1-.45*pore[..., None]))


def _dark_floor(path):
    return _strips(path, [.24, .115, .070], [.13, .060, .038], 22, 2, 33, .6)


def _towel(path):
    n = 512
    y, x = np.mgrid[0:n, 0:n]/n
    rgb = np.ones((n, n, 3))*np.array([.80, .78, .74])*(1-.07*(np.sin(2*pi*40*x)*np.sin(2*pi*40*y) > .2))[..., None]
    r = np.random.default_rng(6)
    for u, v in r.uniform(.08, .92, (6, 2)):
        d = np.hypot((x-u)/.055, (y-v)/.030)
        rgb = np.where((d < 1)[..., None], rgb*np.array([1., .80, .70]), rgb)
    return T._save(path, rgb)


def _stuff():
    return dict(white=K.material('croc_white', (.74, .73, .70), .5), wall=K.material('croc_wall', (.64, .63, .60), .9),
                black=K.material('croc_black', (.020, .020, .022), .28),
                dark=K.material('croc_dark', (.040, .040, .043), .5),
                steel=K.material('croc_steel', (.62, .61, .59), .28, .9), top=K.material('croc_top', (.70, .69, .66), .35),
                china=K.material('croc_china', (.83, .83, .81), .18),
                day=K.material('croc_day', (.80, .92, .90), .5, emit=2.4),
                butcher=K.material('croc_butcher', rough=.45, image=_butcher(K.TEX/'croc_butcher.jpg')))


@K.model
def croc_block(rgb=(.018, .070, .40), size=.0318, high=.0192):
    """Building block with 2 x 2 studs, its bottom's middle at the origin; faces with points every 4 mm."""
    m = K.material('croc_block_%02x%02x%02x' % tuple(int(255*c) for c in rgb), rgb, .3)
    h, n = size/2, 8
    g = np.linspace(-h, h, n+1)
    ring = [(x, -h) for x in g[:-1]]+[(h, y) for y in g[:-1]]+[(x, h) for x in g[:0:-1]]+[(-h, y) for y in g[:0:-1]]
    b = K.loft('block', [[(x*(1-.5e-3/h*e), y*(1-.5e-3/h*e), z) for x, y in ring] for z, e in ((0, 1), (.0005, 0),
            *((z, 0) for z in np.linspace(.0045, high-.0045, 3)), (high-.0005, 0), (high, 1))], m)
    for i, (x, y) in enumerate(((-.008, -.008), (.008, -.008), (.008, .008), (-.008, .008))):
        b = K.join(b, K.move(K.revolve(f'stud_{i}', [(.0031, -.0004), (.0047, -.0004), (.0047, .0041), (.0043, .0045), (.0031, .0045)], m, 20), (x, y, high)))
    return [b]


@K.model
def croc_toy():
    """Green toy crocodile, 178 mm long: nose at the origin, tail along +x, feet at z = 0. In its back a flat plate, 32 mm square, with 4 x 4 small studs (their tops at z = .0488), a ridge before it."""
    skin, plate = K.material('croc_skin', (.075, .150, .040), .35), K.material('croc_plate', (.085, .165, .050), .4)
    flat = .0471
    rows = [(0, .009, .012, .021, 2.2), (.004, .013, .008, .026, 2.4), (.016, .0165, .006, .031, 2.6),
            (.030, .0185, .006, .036, 2.6), (.042, .0190, .006, .043, 2.6), (.050, .0195, .006, .0520, 3.),
            (.0565, .0195, .006, .0545, 3.2), (.0572, .0195, .006, .0560, 3.4),
            (.0576, .0180, .006, flat, 9.), (.0920, .0180, .006, flat, 9.), (.0926, .0190, .006, .0465, 5.),
            (.106, .0185, .006, .0420, 3.), (.125, .0150, .006, .0310, 2.6), (.145, .0110, .005, .0220, 2.4),
            (.165, .0065, .004, .0130, 2.2), (.178, .0020, .004, .0070, 2.)]
    n = 40
    loops = []
    for x, w, a, b, p in rows:
        t = [2*pi*k/n for k in range(n)]
        loops.append([(x, w*np.sign(cos(u))*abs(cos(u))**(2/p), (a+b)/2+(b-a)/2*np.sign(sin(u))*abs(sin(u))**(2/p)) for u in t])
    body = K.loft('body', loops, skin)
    K.paint(body, plate, lambda c, m: m.z > .98 and .057 < c.x < .093 and c.z > .045)
    out = body
    for i in range(4):
        for j in range(4):
            out = K.join(out, K.move(K.extrude(f'stud_{i}{j}', K.circle(.0024, 12), flat-.0008, flat+.0017, plate), (.0628+.008*i, -.012+.008*j, 0)))
    for i, (x, s, f) in enumerate(((.046, 1, -.012), (.046, -1, -.012), (.100, 1, -.010), (.100, -1, -.010))):
        leg = K.loft(f'leg_{i}', [[(x+dx, s*(.0150+dy), z) for dx, dy in K.circle(1., 14) for dx, dy in ((dx*a, dy*b),
                                    )][::s] for z, a, b in ((.034, .008, .005), (.022, .0125, .0095), (.010, .0105,
                                    .0085), (.0042, .008, .008))], skin)
        foot = K.move(K.extrude(f'foot_{i}', K.rounded_rect((-.013, -.0075), (.012, .0075), .005, 4), .0002, .0070, skin, .0015, 2), (x+f, s*.0195, 0))
        out = K.join(K.join(out, leg), foot)
    for i, s in enumerate((1, -1)):
        out = K.join(out, K.move(K.revolve(f'eye_{i}', [(.0045*sin(t), .0045*(1-cos(t))) for t in np.linspace(0, pi, 9)], skin, 14), (.031, s*.0105, .0305)))
    out.name = 'crocodile'
    return [out]


def _carcase(name, x, y0, y1, z0, z1, mat):
    """White cupboard door facing -x, a sunk panel in it."""
    ob = K.box(name, (x, y0, z0), (x+.020, y1, z1), mat, .0015, 1)
    f = .055
    return K.cut(ob, K.box('c', (x-.01, y0+f, z0+f), (x+.007, y1-f, z1-f), mat))


@K.model
def croc_island():
    """The island with all that stands on it and does not move."""
    m = _stuff()
    white, black, dark, steel, china = (m[k] for k in ('white', 'black', 'dark', 'steel', 'china'))
    x0, x1, y0, y1 = .344, 1.125, -.553, .428
    parts = [K.slab('top', (x0, y0, Z-.036), (x1, y1, Z), m['butcher'], .7, .004, 1)]
    a, b, c, d, z0, z1 = x0+.035, x1-.035, y0+.150, y1-.030, FLOOR+.0002, Z-.0364
    parts += [K.box('core', (a+.012, c+.012, FLOOR+.03), (b-.012, d-.012, z1), white), K.box('foot', (a, c, z0), (b, d, FLOOR+.10), white, .002, 1)]
    for i, y in enumerate((c, (c+d)/2-.03, d-.06)):
        parts += [K.box(f'post_{i}', (a, y, FLOOR+.1002), (a+.0118, y+.06, z1), white), K.box(f'post_b{i}', (b-.0118, y, FLOOR+.1002), (b, y+.06, z1), white)]
    for i, (y, s) in enumerate(((c, 1), (d-.0118, 1))):
        parts += [K.box(f'end_{i}', (a+.0120, y, FLOOR+.1002), (b-.0120, y+.0118, z1), white)]
    for i, (p, q) in enumerate(((c+.0602, (c+d)/2-.0302), ((c+d)/2+.0302, d-.0602))):
        parts += [K.box(f'rail_{i}', (a, p, z1-.07), (a+.0118, q, z1), white)]
        n = max(2, round((q-p)/.045))
        parts += [K.box(f'bead_{i}_{k}', (a+.0085, p+(q-p)*(k+.03)/n, FLOOR+.1002), (a+.0118, p+(q-p)*(k+.97)/n, z1-.0702), white) for k in range(n)]
    for i, x in enumerate((x0+.12, x1-.17)):
        parts.append(K.extrude(f'corbel_{i}',
                               [(c-.0002, z1), (c-.120, z1), (c-.120, z1-.03), (c-.06, z1-.09), (c-.03, z1-.20), (c-.0002, z1-.23)],
                               x, x+.045, white, axes='yzx'))
    # Toaster oven.
    t = []
    W, D, H = .345, .235, .185
    t += [K.box('oven', (0, -W/2, .016), (D, W/2, .016+H), black, .006, 2),
          K.box('oven_window', (-.0030, -.075, .046), (-.0002, W/2-.018, .172), K.material('croc_pane', (.035, .037, .040), .06), .001, 1),
          K.box('oven_panel', (-.0020, -W/2+.006, .022), (-.0002, -.082, .194), dark),
          K.sweep('oven_bar', K.smooth([(-.0005, -.060, .176), (-.026, -.060, .176), (-.030, -.050, .176),
                                        (-.030, .140, .176), (-.026, .150, .176),
                                        (-.0005, .150, .176)], 4), K.circle(.0045, 10), steel, (0, 0, 1))]
    for i, z in enumerate((.150, .072)):
        t += [K.move(K.revolve(f'knob_{i}', [(0, 0), (.0225, 0), (.0225, .010), (.0205, .012), (0, .012)], china, 32), (-.0022, -.125, z), (0, -90, 0)),
              K.move(K.revolve(f'knob_in_{i}', [(0, 0), (.0155, 0), (.0140, .012), (0, .013)], dark, 28), (-.0144, -.125, z), (0, -90, 0))]
    t += [K.box(f'oven_foot_{i}', (x, y, .0002), (x+.02, y+.02, .0158), dark) for i, (x, y) in enumerate(((.01, -.16), (.01, .14), (.20, -.16), (.20, .14)))]
    parts += [K.move(p, (.663, -.200, Z), (0, 0, 9.5)) for p in t]
    # Coffee pot on its base, paper cup, plates and bowl, paper towel with a fork, truck, green block, blue cups.
    glass = K.material('croc_glass', (.33, .36, .36), .08)
    pot = [K.revolve('pot_base', [(0, 0), (.070, 0), (.072, .006), (.070, .040), (.060, .050), (0, .050)], black, 44),
           K.revolve('pot', [(0, .0502), (.066, .0502), (.070, .070), (.066, .120), (.050, .165), (.046, .185), (0, .185)], glass, 48),
           K.revolve('pot_lid', [(0, .1852), (.050, .1852), (.054, .195), (.050, .215), (.030, .226), (0, .228)], black, 44),
           K.sweep('pot_handle',
                   K.smooth([(0, -.050, .200), (0, -.088, .206), (0, -.100, .180), (0, -.092, .110), (0, -.0700, .070)], 6),
                   [(-.010, -.006), (.010, -.006), (.010, .006), (-.010, .006)], black, (1, 0, 0))]
    parts += [K.move(p, (.880, .305, Z+.0002)) for p in pot]
    parts += [K.move(K.revolve('paper_cup',
                               [(0, 0), (.027, 0), (.0375, .100), (.0395, .101), (.0405, .106), (.0385, .112), (.034, .118), (.034, .121), (0, .120)],
                               china, 44), (.697, .305, Z+.0024))]
    parts += [K.move(K.revolve('plate',
                               [(0, 0), (.050, 0), (.054, .004), (.086, .016), (.088, .0185), (.084, .0185), (.052, .008), (0, .0065)],
                               china, 60), (.583, .130, Z+.0024)), K.move(K.revolve('bowl',
                               [(0, 0), (.032, 0), (.036, .005), (.060, .030), (.069, .047), (.0665, .0475), (.056, .031), (.032, .008), (0, .0065)],
                               china, 60), (.583, .130, Z+.0024+.0085))]
    paper = K.material('croc_paper', rough=.95, image=_towel(K.TEX/'croc_towel.jpg'))
    nap = np.array([(.366, .068), (.638, .056), (.655, .326), (.372, .312)])
    ob = K.extrude('paper', [tuple(p) for p in K.subdivide([tuple(p) for p in nap], .03)], Z+.0002, Z+.0020, paper)
    M = np.linalg.lstsq(np.c_[nap, np.ones(4)], np.array([(0, 0), (1, 0), (1, 1), (0, 1)]), rcond=None)[0]
    uv = ob.data.uv_layers.get('UVMap') or ob.data.uv_layers.new(name='UVMap')
    for lo in ob.data.loops:
        q = ob.data.vertices[lo.vertex_index].co
        uv.data[lo.index].uv = np.array([q.x, q.y, 1.])@M
    parts.append(ob)
    s = [(-.0009, -.0045), (.0009, -.0045), (.0009, .0045), (-.0009, .0045)]
    f0, f1 = np.array([.441, .062]), np.array([.458, .250])
    u = (f1-f0)/np.linalg.norm(f1-f0)
    v = np.array([-u[1], u[0]])
    L = lambda a, w, z: (*(f0+u*a+v*w), Z+z)
    fork = K.sweep('fork', K.smooth([L(0, 0, .0045), L(.05, 0, .0055), (L(.10, 0, .0075)), L(.125, 0, .0070)], 4),
                   [(p, 1.25*q) for p, q in s], steel, (0, 0, 1))
    fork = K.join(fork, K.extrude('fork_palm',
                                  [L(.124, w, 0)[:2] for w in (-.006, .006)]+[L(.150, w, 0)[:2] for w in (.0115, -.0115)],
                                  Z+.0054, Z+.0078, steel))
    for i in range(4):
        w = -.0098+.00653*i
        fork = K.join(fork, K.sweep(f'tine_{i}', [L(.149, w, .0066), L(.170, w, .0045), L(.190, w, .0062)],
                                    [(-.0009, -.0015), (.0009, -.0015), (.0009, .0015), (-.0009, .0015)], steel, (0, 0, 1)))
    parts.append(fork)
    plum, orange = K.material('croc_plum', (.060, .014, .045), .3), K.material('croc_orange', (.62, .12, .02), .4)
    blue, tyre = K.material('croc_blue', (.02, .16, .48), .3), K.material('croc_tyre', (.018, .018, .018), .8)
    car = [K.loft('truck', [[(x, y, z) for x, y in K.rounded_rect((a, -w), (b, w), .004, 3)] for z, a, b, w in ((.016, .004,
                              .078, .013), (.026, 0, .080, .0165), (.033, .003, .078,
                              .0160))], plum), K.loft('truck_cab', [[(x, y, z) for x, y in K.rounded_rect((a, -w), (b, w),
                              .003, 3)] for z, a, b, w in ((.0332, .026, .064, .0145), (.045, .034, .060, .0120))], blue),
           K.box('truck_front', (-.004, -.013, .015), (-.0002, .013, .027), orange, .001, 1)]
    car += [K.move(K.revolve(f'wheel_{i}', [(0, 0), (.0100, 0), (.0135, .003), (.0135, .011), (.0100, .014), (0, .014)], tyre, 24),
                   (x, y, .0137),
                   (90, 0, 0)) for i, (x, y) in enumerate(((.012, .0320), (.012, -.0180), (.064, .0320), (.064, -.0180)))]
    parts += [K.move(p, (.476, -.2865, Z+.0002), (0, 0, 9)) for p in car]
    parts += [K.move(p, (.4665, -.4265, Z+.0002), (0, 0, 1.5)) for p in croc_block((.42, .60, .16))]
    mint = K.material('croc_mint', (.33, .50, .46), .35)
    parts += [K.move(K.revolve('cups', [(0, 0), (.026, 0), (.038, .120), (.038, .126), (.0395, .128), (.0395, .160),
            (.0365, .160), (.0355, .128), (.024, .003), (0, .003)], mint, 44), (1.045, -.478, Z+.0002))]
    parts.append(K.sweep('cord',
                         K.smooth([(.905, -.300, Z+.012), (.930, -.370, Z+.0050), (.880, -.430, Z+.0050), (.860, -.470, Z+.0050)], 6),
                         K.circle(.0035, 8), black, (0, 0, 1)))
    return parts


@K.model
def croc_room(light=6.):
    """White kitchen round the island: sink under a window, black range, a door into the garden, a white fridge and a bright window on the other side."""
    m = _stuff()
    white, wall, black, dark, steel, top, day = (m[k] for k in ('white', 'wall', 'black', 'dark', 'steel', 'top', 'day'))
    floor = K.material('croc_floor', rough=.28, image=_dark_floor(K.TEX/'croc_floor.jpg'))
    lamp, brass = K.material('croc_lamp', (1., .96, .90), .5, emit=light), K.material('croc_brass', (.16, .12, .07), .35, .8)
    F, X0, X1, Y0, Y1 = FLOOR, -1.6, 2.70, -1.62, 1.62
    parts = [K.slab('floor', (X0-.1, Y0-.1, F-.05), (X1+.1, Y1+.1, F), floor, 1.3, 0, 1),
             K.box('ceiling', (X0-.1, Y0-.1, TOP), (X1+.1, Y1+.1, TOP+.05), white),
             K.box('back_low', (X1, Y0-.1, F+.0002), (X1+.1, Y1+.1, .280), wall),
             K.box('back_a', (X1, Y0-.1, .2802), (X1+.1, -.330, TOP-.0002), wall),
             K.box('back_b', (X1, .540, .2802), (X1+.1, Y1+.1, TOP-.0002), wall),
             K.box('back_up', (X1, -.3298, .960), (X1+.1, .5398, TOP-.0002), wall),
             K.box('side_a', (.500, Y0-.1, F+.0002), (X1-.0002, Y0, TOP-.0002), wall),
             K.box('side_b', (X0, Y0-.1, F+.0002), (-.420, Y0, TOP-.0002), wall),
             K.box('side_up', (-.4198, Y0-.1, 1.18), (.4998, Y0, TOP-.0002), wall),
             K.box('left_a', (.980, Y1, F+.0002), (X1-.0002, Y1+.1, TOP-.0002), wall),
             K.box('left_b', (X0, Y1, F+.0002), (.120, Y1+.1, TOP-.0002), wall),
             K.box('left_low', (.1202, Y1, F+.0002), (.9798, Y1+.1, -.12), wall),
             K.box('left_up', (.1202, Y1, 1.10), (.9798, Y1+.1, TOP-.0002), wall),
             K.box('behind', (X0-.1, Y0-.1, F+.0002), (X0-.0002, Y1+.1, TOP-.0002), wall),
             K.box('rail', (.62, Y0+.0002, .130), (1.93, Y0+.016, .155), white, .002, 1),
             K.box('skirt', (.62, Y0+.0002, F+.0002), (1.93, Y0+.014, F+.13), white, .002, 1)]
    # Windows: panes, frames, sill with bottles and a plant.
    parts += [K.box('pane', (X1+.060, -.3298, .2802), (X1+.066, .5398, .9598), day),
              K.box('case_a', (X1-.016, -.400, .235), (X1-.0002, -.3302, 1.03), white, .002, 1),
              K.box('case_b', (X1-.016, .5402, .235), (X1-.0002, .612, 1.03), white, .002, 1),
              K.box('case_c', (X1-.016, -.3300, .9602), (X1-.0002, .5400, 1.03), white, .002, 1),
              K.box('sill', (X1-.040, -.42, .252), (X1+.0598, .63, .2798), white, .003, 1),
              K.box('mullion', (X1+.040, .090, .2804), (X1+.0598, .120, .9596), white),
              K.box('sash', (X1+.040, -.3296, .600), (X1+.0598, .5396, .630), white)]
    for i, (y, r, h, c) in enumerate(((.44, .030, .17, (.05, .28, .20)), (.34, .026, .11, (.10, .45, .40)),
            (.05, .024, .15, (.60, .22, .12)), (-.18, .035, .09, (.55, .58, .52)))):
        parts.append(K.move(K.revolve(f'bottle_{i}', [(0, 0), (r, 0), (r, .65*h), (.4*r, .8*h), (.4*r, h), (0, h)],
                                      K.material(f'croc_bottle_{i}', c, .25), 24), (X1+.012, y, .2800)))
    parts += [K.sweep(f'leaf_{i}',
                      [(X1+.012, -.18, .365), (X1+.002, -.18+.03*(i-1.5), .43), (X1-.012, -.18+.06*(i-1.5), .45+.02*(i % 2))],
                      [(-.004, -.010), (.004, -.010), (.004, .010), (-.004, .010)],
                      K.material('croc_leaf', (.05, .20, .05), .6), (1, 0, 0)) for i in range(4)]
    # The counter with sink, drawers and doors, turned a little: its front runs from (1.945, -.76) to (2.05, 1.6).
    c0, z = 1.985, .0125
    a, b, p, q = 2.095, 2.480, -.085, .560
    parts += [K.box('counter_a', (c0-.022, -.765, z-.038), (X1-.0002, p, z), top, .003, 1),
              K.box('counter_b', (c0-.022, q, z-.038), (X1-.0002, Y1-.0002, z), top, .003, 1),
              K.box('counter_c', (c0-.022, p+.0002, z-.038), (a, q-.0002, z), top, .003, 1),
              K.box('counter_d', (b, p+.0002, z-.038), (X1-.0002, q-.0002, z), top, .003, 1),
              K.box('splash', (X1-.018, -.765, z+.0002), (X1-.0002, Y1-.0002, z+.10), top, .002, 1)]
    china = m['china']
    parts += [K.box('basin', (a-.010, p-.010, z-.19), (b+.010, q+.010, z-.18), china), *(K.box(f'basin_{i}', l, h, china) for i, (l, h) in enumerate((((a-.010,
            p-.010, z-.1798), (a-.0002, q+.010, z-.0384)), ((b+.0002, p-.010, z-.1798), (b+.010, q+.010, z-.0384)), ((a,
            p-.010, z-.1798), (b, p-.0002, z-.0384)), ((a, q+.0002, z-.1798), (b, q+.010, z-.0384)))))]
    parts += [K.box(f'lip_{i}', l, h, china, .003, 2) for i, (l, h) in enumerate((((a-.03, p-.03, z+.0002), (a, q+.03, z+.012)),
            ((b, p-.03, z+.0002), (b+.05, q+.03, z+.012)), ((a+.0002, p-.03, z+.0002), (b-.0002, p, z+.012)),
            ((a+.0002, q, z+.0002), (b-.0002, q+.03, z+.012))))]
    parts += [K.sweep('tap',
                      K.smooth([(b+.025, .225, z+.0124), (b+.025, .225, z+.12), (b-.01, .225, z+.155), (b-.09, .225, z+.130)], 6),
                      K.circle(.011, 12), steel, (0, 1, 0)), K.box('tap_foot', (b+.005, .150, z+.0122),
                      (b+.045, .300, z+.026), steel, .004, 2), K.sweep('tap_lever',
                      [(b+.030, .225, z+.15), (b+.020, .225, z+.20)], K.circle(.006, 10), steel, (0, 1, 0))]
    parts += [K.box('body', (c0+.0204, -.750, F+.10), (X1-.0002, p-.012, z-.0384), white),
              K.box('body_2', (c0+.0204, q+.012, F+.10), (X1-.0002, Y1-.0002, z-.0384), white),
              K.box('body_3', (c0+.0204, p-.0118, F+.10), (X1-.0002, q+.0118, z-.20), white),
              K.box('body_4', (c0+.0204, p-.0118, z-.1998), (c0+.040, q+.0118, z-.0384), white),
              K.box('toe', (c0+.08, -.750, F+.0002), (X1-.0002, Y1-.0002, F+.0998), dark)]
    for i, (u, v) in enumerate(((-.745, -.110), (-.106, .235), (.239, .580), (.584, 1.085), (1.089, 1.600))):
        if i == 0:
            parts += [K.box('washer', (c0-.004, u, F+.12), (c0+.0202, v, -.165), white, .003, 1),
                      K.box('washer_panel', (c0-.010, u, -.160), (c0+.0202, v, z-.042), white, .003, 1),
                      K.box('washer_grip', (c0-.0122, u+.12, -.110), (c0-.0102, v-.12, -.085), dark)]
        else:
            parts += [K.box(f'drawer_{i}', (c0, u, -.170), (c0+.0202, v, z-.045), white, .002, 1), _carcase(f'door_{i}', c0, u, v, F+.11, -.175, white)]
            for j, (y, h) in enumerate((((u+v)/2, -.095), (u+.035, -.26))):
                parts.append(K.move(K.revolve(f'pull_{i}{j}', [(0, 0), (.010, 0), (.008, .010), (.020, .016), (.017, .022), (0, .024)], brass, 20),
                                    (c0-.0002, y, h), (0, -90, 0)))
    parts += [K.box('upper', (2.37, -1.05, .500), (X1-.0002, -.42, TOP-.0004), white, .002, 1),
              K.box('upper_glass', (2.366, -.72, .56), (2.3698, -.48, TOP-.06), K.material('croc_pane2', (.10, .12, .13), .08)),
              K.box('upper_2', (2.37, .66, .500), (X1-.0002, Y1-.0004, TOP-.0004), white, .002, 1),
              *(_carcase(f'upper_door_{i}', 2.3494, u, v, .505, TOP-.01, white) for i, (u, v) in enumerate(((.665, 1.135), (1.140, 1.610))))]
    # On the counter: dish rack, coffee machine, paper roll, a chrome toaster.
    parts += [K.box('rack_tray', (2.18, -.44, z+.0002), (2.52, -.14, z+.02), dark, .004, 2), *(K.sweep(f'rack_{i}',
                                  [(2.19+.027*i, -.43, z+.0202), (2.19+.027*i, -.43, z+.10), (2.19+.027*i, -.15, z+.10), (2.19+.027*i, -.15, z+.0202)],
                                  K.circle(.002, 6), steel, (1, 0, 0)) for i in range(12))]
    parts += [K.box('coffee', (2.38, -.690, z+.0002), (2.62, -.500, z+.035), black, .006, 2), K.box('coffee_back', (2.54,
                               -.690, z+.0352), (2.62, -.500, z+.215), black, .004, 1), K.box('coffee_top', (2.38, -.690,
                               z+.2152), (2.62, -.500, z+.290), black, .008, 2), K.move(K.revolve('coffee_pot',
                               [(0, 0), (.055, 0), (.062, .030), (.055, .090), (.045, .110), (0, .110)],
                               K.material('croc_pot', (.06, .06, .06), .08), 32), (2.455, -.595, z+.0354))]
    parts += [K.move(K.revolve('roll', [(.020, 0), (.060, 0), (.060, .27), (.020, .27)], white, 36), (2.20, .800, z+.0002)),
              K.box('chrome', (2.30, .98, z+.0002), (2.48, 1.28, z+.19), steel, .02, 3)]
    # Range, its back panel, a paper bag; hood shelf; switch; the garden door.
    s0, s1, sx = -1.545, -.772, 1.955
    parts += [K.box('range', (sx, s0, F+.02), (X1-.0002, s1, .004), black, .003, 1),
              K.box('range_top', (sx-.015, s0, .0042), (X1-.0002, s1, .022), black, .004, 2),
              K.box('range_panel', (sx-.012, s0+.004, -.115), (sx-.0002, s1-.004, .002), black, .002, 1),
              K.box('range_door', (sx-.030, s0+.006, -.660), (sx-.0002, s1-.006, -.122), black, .004, 2),
              K.box('range_glass', (sx-.0318, s0+.12, -.55), (sx-.0302, s1-.12, -.26), K.material('croc_pane', (.035, .037, .040), .06)),
              K.box('range_bar', (sx-.075, s0+.05, -.185), (sx-.055, s1-.05, -.165), steel, .005, 2),
              *(K.box(f'range_post_{i}', (sx-.0548, y, -.182), (sx-.0302, y+.02, -.168), steel) for i, y in enumerate((s0+.07, s1-.09))),
              K.box('range_drawer', (sx-.022, s0+.006, F+.05), (sx-.0002, s1-.006, -.666), dark, .004, 2),
              K.box('range_back', (X1-.090, s0, .0222), (X1-.0004, s1, .240), black, .004, 1),
              K.box('range_strip', (X1-.094, s0+.02, .09), (X1-.0902, s1-.02, .225), steel),
              K.box('range_clock', (X1-.0962, -1.22, .135), (X1-.0942, -1.10, .175), K.material('croc_clock', (.05, .12, .5), .3, emit=.8)), *(K.box(f'burner_{i}', (x, y, .0222), (x+.22, y+.30, .040), dark, .004, 1) for i, (x, y) in enumerate(((2.02, -1.50), (2.02, -1.14), (2.32, -1.50), (2.32, -1.14)))), K.move(K.loft('bag', [[(x, y, h) for x, y in K.rounded_rect((-.05-e,
                      -.07-e), (.05+e,
                      .07+e), .015, 3)] for h, e in ((0, 0), (.10, .008), (.16, -.005), (.20, -.030))], K.material('croc_bag', (.40, .28, .18), .9)), (2.30, -1.08, .0404))]
    parts += [K.box('cloth', (sx-.0795, -1.06, -.47), (sx-.0755, -.88, -.160), K.material('croc_cloth', (.50, .46, .42), .95)),
              K.box('hood', (2.20, s0, .62), (X1-.0004, s1-.29, .76), white, .004, 1),
              K.box('switch', (.700, Y0+.0002, .285), (.770, Y0+.007, .400), K.material('croc_plate2', (.55, .48, .32), .5), .002, 1)]
    parts += [K.box('jamb_a', (.500, Y0+.0002, F+.0004), (.585, Y0+.022, 1.27), white, .003, 1),
              K.box('jamb_b', (-.505, Y0+.0002, F+.0004), (-.420, Y0+.022, 1.27), white, .003, 1),
              K.box('jamb_c', (-.4198, Y0+.0002, 1.1802), (.4998, Y0+.022, 1.27), white, .003, 1),
              K.box('gd_a', (.360, Y0-.055, F+.004), (.4996, Y0-.012, 1.1798), white, .002, 1),
              K.box('gd_b', (-.4196, Y0-.055, F+.004), (-.290, Y0-.012, 1.1798), white, .002, 1),
              K.box('gd_low', (-.2898, Y0-.055, F+.004), (.3598, Y0-.012, -.62), white),
              K.box('gd_top', (-.2898, Y0-.055, 1.05), (.3598, Y0-.012, 1.1798), white),
              K.box('gd_pane', (-.2898, Y0-.050, -.6198), (.3598, Y0-.044, 1.0498), day),
              *(K.box(f'gd_bar_{i}', (-.2898, Y0-.0438, h), (.3598, Y0-.018, h+.022),
                      white) for i, h in enumerate((-.36, -.06, .24, .54, .82))), *(K.box(f'gd_up_{i}',
                      (x, Y0-.0438, -.6196), (x+.020, Y0-.020, 1.0496),
                      white) for i, x in enumerate((-.08, .13))), K.move(K.revolve('gd_knob',
                      [(0, 0), (.012, 0), (.012, .025), (.026, .035), (.024, .055), (0, .060)], brass, 24), (.445, Y0-.0118,
                      -.03), (-90, 0, 0))]
    # The other side: fridge, a bright window.
    parts += [K.box('fridge', (1.02, .960, F+.02), (1.72, Y1-.0004, .80), white, .006, 2),
              K.box('fridge_door', (1.025, .900, F+.06), (1.715, .9596, .30), white, .012, 3),
              K.box('fridge_door_2', (1.025, .900, .310), (1.715, .9596, .795), white, .012, 3),
              K.box('fridge_grip', (1.050, .872, -.20), (1.072, .8998, .22), white, .004, 1),
              K.box('pane_l', (.1202, Y1+.060, -.1198), (.9798, Y1+.066, 1.0998), day), K.box('left_bar', (.1202, Y1+.036, .47), (.9798, Y1+.0598, .50), white), *(K.box(f'left_case_{i}', l, h, white, .003, 1) for i, (l, h) in enumerate((((.040,
                      Y1-.018, -.20), (.1200, Y1-.0002, 1.18)), ((.980, Y1-.018, -.20), (1.0196, Y1-.0002, 1.18)), ((.1202,
                      Y1-.018, 1.1002), (.9798, Y1-.0002, 1.18)), ((.1202, Y1-.030, -.16), (.9798, Y1-.0002, -.1202))))),
              K.loft('coat', [[(x, y, h) for x, y in K.rounded_rect((.30-e, 1.16-e/2), (.62+e, 1.42+e/2), .06, 5)] for h, e in ((F+.0004, .02),
                      (-.60, .05), (-.30, .04), (-.12, -.03), (-.05, -.09))], K.material('croc_coat', (.018, .022,
                      .050), .9))]
    parts += [K.box('rug', (1.10, .55, F+.0002), (1.85, 1.50, F+.008), K.material('croc_rug', (.20, .20, .19), .95), .003, 1)]
    parts += [K.box(f'lamp_{i}', (x-.16, y-.16, TOP-.02), (x+.16, y+.16, TOP-.0004), lamp, .01,
                    2) for i, (x, y) in enumerate(((.75, 0.), (1.7, -.4), (-.6, .3)))]
    return K.cut_up(parts)
