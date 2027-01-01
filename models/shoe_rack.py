"""The dining room of DROID's TRI recordings of 24 and 25 October 2023 with its black wire shoe rack: rack, table with and without the terry cloth, running shoes, room.
Rack, table and what stands on it are given in the rack's frame: origin at the foot of the post nearest to the arm and to the second camera, x across the rack (away from the arm), y along it."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T

W, L, TOP, LOW, HOOP = .291, .800, .3185, .1440, .4110      # width, length, middle of the upper and lower rails, of the hoops, above the feet
WIRE, PITCH = .0018, .0308
CROSS = .180, .378, .398, .588                              # wires across, under the long ones


@K.model
def black_shoe_rack():
    """Two shelves of black wire between two hoops of steel tube."""
    lack = K.material('rolltop_rack', (.032, .026, .024), .32)
    parts = []
    for i, v in enumerate((0, L)):
        bend = [(.045*(1-cos(a)), v, HOOP-.045*(1-sin(a))) for a in np.linspace(0, pi/2, 7)]
        path = [(0, v, .0002), (0, v, .2)]+bend+[(W-x, v, z) for x, v, z in bend[::-1]]+[(W, v, .2), (W, v, .0002)]
        parts.append(K.sweep(f'hoop_{i}', path, K.circle(.0070, 16), lack, up=(0, 1, 0)))
        parts.append(K.sweep(f'foot_bar_{i}', [(0, v, .022), (W, v, .022)], K.circle(.0058, 12), lack, up=(0, 1, 0)))
    for k, h in (('top', TOP), ('low', LOW)):
        for i, u in enumerate((0, W)):
            parts.append(K.sweep(f'{k}_rail_{i}', [(u, .001, h), (u, L-.001, h)], K.circle(.0066, 14), lack, up=(0, 0, 1)))
        for i in range(8):
            parts.append(K.sweep(f'{k}_wire_{i}',
                                 [(W/2+(i-3.5)*PITCH, .0005, h+.0010), (W/2+(i-3.5)*PITCH, L-.0005, h+.0010)],
                                 K.circle(WIRE, 8), lack, up=(0, 0, 1)))
        for i, v in enumerate((.0065, *CROSS, L-.0065)):
            parts.append(K.sweep(f'{k}_cross_{i}', [(.001, v, h-.0025), (W-.001, v, h-.0025)], K.circle(.0022, 8), lack, up=(0, 0, 1)))
    return parts


def _terry():
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    v = .5+.5*np.sin(2*pi*60*y+1.5*T._noise(n, n, (6, 6), 11))
    broad = np.clip(1.6*np.sin(2*pi*3*y+.7), 0, 1)*.35
    c = T._mix((.76, .56, .36), np.array((.60, .41, .25)), np.clip(.35*v*T._noise(n, n, (30, 8), 5)+broad*T._noise(n, n, (4, 4), 9)*1.6, 0, 1))
    return K.material('rolltop_terry', rough=.98, image=T._save(K.TEX/'rolltop_terry.jpg', c*(.86+.28*T._noise(n, n, (200, 200), 2))[..., None]))


def _mahogany():
    n = 1024
    y = np.linspace(0, 1, n, endpoint=False)[:, None]+.04*T._noise(n, n, (5, 2), 4)
    t = .5*(.5+.5*np.sin(2*pi*11*y+5*T._noise(n, n, (5, 1), 3)))+.5*T._noise(n, n, (90, 3), 4)
    return K.material('rolltop_mahogany', rough=.30,
                      image=T._save(K.TEX/'rolltop_mahogany.jpg', T._mix((.36, .15, .075), np.array((.22, .085, .045)), np.clip(t, 0, 1))))


@K.model
def shoe_dining_table(cloth=True, u=(-.172, 1.25), v=(-.105, .930), edge=.430, ground=-.720):
    """Long dining table with rounded corners on turned legs. z = 0 is what the rack stands on: the terry cloth, which covers the end near the arm up to x = edge and hangs down 20 cm, or the bare wood."""
    wood = _mahogany()
    t = .0040 if cloth else 0.
    r = .115
    full = K.rounded_rect((u[0], v[0]), (u[1], v[1]), r, 12)
    top = K.extrude('top', full, -t-.028, -t-(.0003 if cloth else 0), wood, .003, 2)
    K.box_uv(top, .7)
    parts = [top, K.extrude('apron', K.rounded_rect((u[0]+.09, v[0]+.09), (u[1]-.09, v[1]-.09), .06, 6), -t-.10, -t-.0282, wood)]
    for i, x in enumerate((u[0]+.42, u[1]-.42)):              # two pillars on three curved feet each
        y = sum(v)/2
        parts.append(K.move(K.revolve(f'pillar_{i}', [(0, .20), (.040, .20), (.046, .24), (.030, .30), (.050, .40),
                (.030, .52), (.045, -.10-t-ground-.001), (0, -.10-t-ground-.001)], wood, 24), (x, y, ground)))
        for k in range(3):
            a = radians(120*k+(0 if i else 180))
            path = K.smooth([(x+r_*cos(a), y+r_*sin(a), ground+z) for r_, z in ((.02, .27), (.12, .23), (.22, .10), (.31, .035), (.36, .030))], 6)
            parts.append(K.sweep(f'claw_{i}{k}', path, K.rounded_rect((-.022, -.016), (.022, .016), .008, 3), wood, up=(0, 0, 1)))
    if cloth:
        terry = _terry()
        near = [p for p in full if p[0] < u[0]+r+.001]       # the outline from the edge of the cloth round the end near the arm
        lo, hi = sorted((p for p in near if p[1] < v[0]+r+.01), key=lambda p: -p[0]), sorted((p for p in near if p[1] > v[1]-r-.01), key=lambda p: p[0])
        line = [(edge, v[0]), *lo, *hi, (edge, v[1])]
        sheet = K.extrude('cloth', line, -t, 0, terry)
        P = np.array(K.subdivide(line, .02))
        P = P[:next(i for i, p in enumerate(P) if np.hypot(*(p-line[-1])) < 1e-6)+1]
        d = np.gradient(P, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], 1)/np.hypot(*d.T)[:, None]
        loops = []
        for i, (p, m) in enumerate(zip(P, n)):
            wave = .012*sin(i*.9)+.007*sin(i*.37+1)
            f = lambda o, z: (*(p+m*o), z)
            loops.append([f(.0006, -.0002), f(.0045, -.0010), f(.0060, -.006), f(.012+.5*wave+.006, -.09),
                          f(.020+wave+.010, -.200), f(.016+wave+.010, -.201), f(.008+.5*wave+.006, -.09), f(.0012, -.007)])
        skirt = K.loft('cloth_side', loops, terry)
        parts += [K.box_uv(sheet, .45), K.box_uv(skirt, .45)]
    return parts


# shape of the shoe: along x from the heel (0) to the toe (.275), the wearer's inner side at +y
_X = np.array([0, .003, .010, .030, .060, .100, .140, .180, .205, .235, .256, .269, .275])
_IN = np.array([.004, .015, .0235, .0340, .0365, .0310, .0340, .0450, .0470, .0400, .0265, .0125, .003])
_OUT = np.array([.004, .015, .0235, .0345, .0385, .0385, .0430, .0500, .0510, .0440, .0300, .0145, .003])


def _curve(x, xs, ys):
    """Smooth curve through points that never overshoots them (monotone cubic)."""
    xs, ys, x = np.asarray(xs, float), np.asarray(ys, float), np.asarray(x, float)
    h, d = np.diff(xs), np.diff(ys)/np.diff(xs)
    m = np.concatenate([[d[0]], [0. if a*b <= 0 else 3*(p+q)/((2*q+p)/a+(q+2*p)/b) for a, b, p, q in zip(d, d[1:], h, h[1:])], [d[-1]]])
    i = np.clip(np.searchsorted(xs, x)-1, 0, len(h)-1)
    t = (np.clip(x, xs[0], xs[-1])-xs[i])/h[i]
    return ys[i]*(1+2*t)*(1-t)**2+h[i]*m[i]*t*(1-t)**2+ys[i+1]*t*t*(3-2*t)+h[i]*m[i+1]*t*t*(t-1)


def _under(x):
    """Height of the sole's underside: lifted at the back of the heel, under the arch and at the toe."""
    return _curve(x, [0, .012, .030, .098, .112, .138, .155, .205, .240, .275], [.012, .003, 0, 0, .007, .006, 0, 0, .007, .022])


def _rim(x):
    """Upper edge of the white midsole."""
    return _curve(x, [0, .05, .10, .15, .20, .25, .275], [.047, .044, .036, .031, .029, .032, .037])


def _ridge(x):
    """The shoe's outline seen from the side: heel tab, dip of the collar, tongue, instep, toe."""
    return _curve(x, [.0, .012, .030, .055, .085, .112, .140, .165, .200, .235, .258, .272],
                  [.090, .096, .093, .080, .072, .083, .102, .090, .068, .057, .050, .036])


def _knit(name='rolltop_knit', light=(.42, .50, .66), dark=(.17, .20, .30)):
    n = 256
    y, x = np.mgrid[0:n, 0:n]/n
    holes = (np.sin(2*pi*8*x+pi*(np.floor(y*16) % 2))*.5+.5)*(np.sin(2*pi*8*y)*.5+.5)
    return K.material(name, rough=.85, image=T._save(K.TEX/f'{name}.jpg', T._mix(light, np.array(dark), np.clip(holes*1.5-.5, 0, 1))))


@K.model
def sneaker(side=1, wall=.0075, bow=True, pair='blue'):
    """Grey-blue running shoe, 27.5 cm; side 1: the right one. Stands on z = 0, the heel at the origin, the toe towards +x; the collar's padded wall is `wall` thick.
    pair: 'blue' with a silver middle, or 'navy', grey mesh with dark blue sides."""
    white, green = K.material('rolltop_midsole', (.80, .77, .73), .7), K.material('rolltop_outsole', (.13, .15, .13), .8)
    silver = K.material('rolltop_silver', (.72, .72, .69), .35, .3)
    knit, lining, lace = _knit(), K.material('rolltop_lining', (.60, .56, .54), .95), K.material('rolltop_lace', (.80, .76, .71), .9)
    gold = K.material('rolltop_toecap', (.66, .60, .40), .35, .3)
    if pair == 'navy':
        knit, silver = _knit('rolltop_knit_grey', (.58, .57, .53), (.32, .31, .30)), K.material('rolltop_navy', (.10, .12, .27), .6)
        gold = K.material('rolltop_toe_grey', (.50, .49, .46), .7)
    s = np.concatenate([np.linspace(0, .03, 9), np.linspace(.04, .24, 26), np.linspace(.247, .275, 11)])

    def ring(z, grow=0., shrink=1.):
        a = [(x, side*(_curve(x, _X, _IN)*shrink+grow), z(x)) for x in s]
        b = [(x, -side*(_curve(x, _X, _OUT)*shrink+grow), z(x)) for x in s[::-1]]
        q = [((x-.1375)*(1+grow/.1375)+.1375, y, h) for x, y, h in a+b]
        return q if side < 0 else q[::-1]
    part = lambda f: (lambda x: _under(x)+f*(_rim(x)-_under(x)))
    sole = K.loft('sole', [ring(part(0), -.004), ring(part(.12), -.0005), ring(part(.34), .0010), ring(part(.62), .0010),
                           ring(part(.90), .0010), ring(part(1.), -.0008)], white)
    K.paint(sole, green, lambda p,
            n: p.z < _under(min(max(p.x, 0), .275))+.35*(_rim(min(max(p.x, 0), .275))-_under(min(max(p.x, 0), .275))) and (p.x < .115 or n.z < -.5))
    # the upper: arches across the foot, one behind the other
    xs = np.concatenate([[.0035, .006, .010, .016], np.linspace(.024, .250, 51), [.257, .263, .268, .2715]])
    q = np.linspace(0, pi, 25)
    loops = []
    for x in xs:
        z0, h = _rim(x)-.006, _ridge(x)-_rim(x)+.006
        k = np.interp(x, [.10, .16], [.30, .75])             # square shoulders round the collar, a round instep
        lean = np.interp(x, [.06, .16], [.10, .0])
        w = [(1 if y > 0 else -1)*abs(y)**k for y in np.cos(q)]
        a = [(x, side*(_curve(x, _X, _IN if c > 0 else _OUT)*.93*c*(1-lean*sin(t))), z0+h*sin(t)**k) for c, t in zip(w, q)]
        loops.append([(x, a[0][1], z0-.004)]+a+[(x, a[-1][1], z0-.004)])
    upper = K.loft('upper', loops, knit)
    inner = []
    for z in np.linspace(.034, .125, 20):                  # points every 4 mm where the jaws touch
        g = np.linspace(.014, .128, 24)
        half = lambda x, side_: np.maximum(_curve(x, _X, side_)*.93*(1-.10*np.interp(x, [.06, .16], [1., 0]))-wall,
                .001)*np.clip((1-((x-.071)/.0575)**4), .02, 1)**.5
        a = [(x, side*half(x, _IN), z) for x in g]+[(x, -side*half(x, _OUT), z) for x in g[::-1]]
        inner.append(a)
    upper = K.box_uv(K.cut(upper, K.loft('opening', inner, lining)), .040)
    x0 = lambda p: min(max(p.x, 0), .275)
    K.paint(upper, lining, lambda p, n: p.x < .135 and p.z < .5 and (abs(n.z) < .95) and (n.y*p.y < 0) and p.z < _ridge(x0(p))+.01 and p.x > .008)
    K.paint(upper, silver, lambda p, n: .112 < p.x-.35*(p.z-.05) < .212 and n.y*p.y >= 0 and p.z > .03)
    K.paint(upper, gold, lambda p, n: p.x > .250)
    parts = [sole, upper]
    # tongue and laces
    parts.append(K.loft('tongue', [[(x, y, z+d) for y, d in ((-.019, -.003), (.019, -.003), (.017, .003), (-.017, .003))] for x, z in ((.122, .107),
            (.136, .1045), (.160, .0925), (.190, .0745))], lining))
    for i, x in enumerate((.148, .162, .176, .190, .204)):
        z = float(_ridge(x))
        path = [(x, y, z+.0012-.0135*(y/.022)**2) for y in np.linspace(-.022, .022, 7)]
        parts.append(K.sweep(f'lace_{i}', path, K.circle(.0021, 8), lace, up=(1, 0, 0)))
    if bow:
        knot = np.array([.143, 0, float(_ridge(.143))+.0060])
        for i, a in enumerate((60, -75)):
            d = np.array([cos(radians(a)), sin(radians(a)), 0])
            e = np.array([-d[1], d[0], 0])
            pts = [knot+d*.003+e*.002, knot+d*.020+e*.010+[0, 0, .002], knot+d*.032+[0, 0, -.004], knot+d*.018-e*.009+[0, 0, .001], knot+d*.003-e*.002]
            parts.append(K.sweep(f'bow_{i}', K.smooth([tuple(p) for p in pts], 5), K.circle(.0018, 8), lace, up=(0, 0, 1)))
        parts.append(K.move(K.revolve('knot', [(0, -.004), (.004, -.003), (.0052, 0), (.004, .003), (0, .004)], lace, 14), tuple(knot)))
    return parts


@K.model
def shoe_table_things():
    """What stands on the dining table beside the rack and is not touched, in the rack's frame."""
    white, red, glass = K.material('rolltop_tub_lid', (.92, .92, .92), .5), K.material('rolltop_tub', (.62, .05, .07), .35), K.material('rolltop_jar', (.60, .62, .66), .3)
    black, lime, steel = K.material('rolltop_black', (.05, .05, .055), .4), K.material('rolltop_ball', (.66, .80, .16), .9), K.material('rolltop_steel', (.62, .64, .66), .35, .6)
    cream, dark, green = K.material('rolltop_oven', (.86, .85, .80), .35), K.material('rolltop_oven_glass', (.05, .035, .03), .2), K.material('rolltop_tin', (.07, .45, .32), .5)
    parts = [K.box('oven', (1.00, .02, -.0032), (1.22, .42, .205), cream, .012, 3), K.box('oven_door', (.9940, .125, .030), (.9998, .400, .170), dark, .002, 1), K.sweep('oven_handle', [(.985, .14, .178), (.985, .385, .178)], K.circle(.007, 10), cream, up=(0, 0, 1))]
    parts += [K.move(K.revolve(f'oven_knob_{i}', [(0, 0), (.017, 0), (.014, .016), (0, .017)], cream, 20), (.9998, .072, z), (0, -90, 0)) for i, z in enumerate((.055, .110, .165))]
    parts.append(K.move(K.revolve('tub', [(0, 0), (.055, 0), (.062, .080), (0, .080)], red, 36), (.660, .075, -.0036)))
    parts.append(K.move(K.revolve('tub_lid', [(0, .0802), (.066, .0802), (.066, .104), (0, .106)], white, 36), (.660, .075, -.0036)))
    parts.append(K.move(K.revolve('jar', [(0, 0), (.045, 0), (.047, .07), (.032, .10), (0, .10)], glass, 32), (.500, .110, -.0036)))
    parts.append(K.move(K.revolve('can', [(0, 0), (.034, 0), (.034, .085), (.030, .085), (.030, .004), (0, .004)], black, 32), (.330, .200, .0004)))
    parts.append(K.move(K.revolve('mug', [(0, 0), (.036, 0), (.040, .085), (.036, .085), (.032, .005), (0, .005)], black, 32), (.560, .245, -.0036)))
    parts.append(K.move(K.revolve('lid', [(0, 0), (.022, 0), (.022, .010), (0, .010)], steel, 28), (.215, .405, .0004)))
    parts.append(K.sweep('spoon', [(.262, .345, .004), (.275, .400, .004)], K.oval(0, 0, .003, .002, .002, n=10), steel, up=(0, 0, 1)))
    for i, (x, y) in enumerate(((.235, .330), (.300, .385), (.340, .440))):
        parts.append(K.move(K.revolve(f'nut_{i}', [(0, 0), (.008, 0), (.008, .006), (0, .006)], steel, 6), (x, y, .0004)))
    a = K.box('keyboard', (-.075, -.22, 0), (.075, .22, .020), black, .004, 2)
    parts.append(K.move(a, (.660, .640, -.0036), (0, 0, 8)))
    parts.append(K.move(K.box('packet', (-.06, -.025, 0), (.06, .025, .012), green, .004, 2), (.50, .575, -.0036), (0, 0, 35)))
    return parts


@K.model
def shoe_dining_room(ground=-.760):
    """The dining room round the table, in the world's frame: grey-green walls, brown carpet, a white hutch under the window, chairs, picture frames, a door."""
    wall, carpet = K.material('rolltop_dining_wall', (.70, .69, .63), .9), K.material('rolltop_dining_carpet', (.33, .27, .22), .95)
    trim = K.material('rolltop_trim', (.83, .82, .79), .6)
    parts = [K.box('floor', (-2.3, -2.25, ground-.05), (3.4, 3.0, ground), carpet),
             K.box('wall_far', (3.3002, -2.25, ground+.0002), (3.4, 3.0, 1.75), wall),
             K.box('wall_left', (-2.3, 2.901, ground+.0002), (3.2998, 3.0, 1.75), wall),
             K.box('wall_right', (-2.3, -2.25, ground+.0002), (3.2998, -2.151, 1.75), wall),
             K.box('wall_back', (-2.4, -2.25, ground+.0002), (-2.3002, 3.0, 1.75), wall),
             K.box('ceiling', (-2.4, -2.25, 1.7502), (3.4, 3.0, 1.80), trim)]
    lamp = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.72), (x+.70, y+.70, 1.7500),
                    lamp) for i, (x, y) in enumerate(((.20, -.40), (.20, 1.20), (-1.4, .20), (.20, -1.50), (1.90, .20)))]
    # built-in white cupboards under the windows, as the first camera sees them
    pane, knob = K.material('rolltop_pane', (.30, .34, .33), .15), K.material('rolltop_pull', (.55, .53, .50), .3, .6)
    parts += [K.box('bank', (.82, -2.1508, ground+.0002), (2.36, -1.75, .02), trim, .003, 1),
              K.box('bank_top', (.80, -2.1508, .0202), (2.38, -1.72, .05), trim, .006, 2)]
    for i in range(2):
        for j in range(3):
            z = ground+.08+.235*j
            parts.append(K.box(f'drawer_{i}{j}', (.86+.75*i, -1.7498, z), (1.57+.75*i, -1.738, z+.215), trim, .003, 1))
            parts += [K.move(K.revolve(f'pull_{i}{j}{k}', [(0, 0), (.012, 0), (.015, .018), (0, .024)], knob, 16),
                             (1.03+.37*k+.75*i, -1.7378, z+.11), (90, 0, 0)) for k in range(2)]
    for n, a, b, k in (('left', 2.385, 3.28, 2), ('right', -1.10, .795, 4)):
        parts += [K.box(f'{n}_case', (a, -2.1508, ground+.0002), (b, -1.75, .22), trim, .003, 1),
                  K.box(f'{n}_top', (a-.004, -2.1508, .2202), (b+.004, -1.72, .25), trim, .006, 2)]
        w = (b-a)/k
        for i in range(k):
            x = a+i*w
            parts += [K.box(f'{n}_door_{i}', (x+.02, -1.7498, ground+.06), (x+w-.02, -1.732, .16), trim, .003, 1),
                      K.box(f'{n}_glass_{i}', (x+.08, -1.7318, ground+.13), (x+w-.08, -1.7305, -.20), pane)]
            parts += [K.box(f'{n}_light_{i}{q}', (x+.08+(w-.16)/3*q+.008, -1.7318, -.17), (x+.08+(w-.16)/3*(q+1)-.008, -1.7305, .10), pane) for q in range(3)]
    sky = K.material('rolltop_window', (.90, .95, 1.), .4, emit=1.6)
    parts += [K.box('window', (1.10, -2.1508, .36), (2.30, -2.135, 1.45), sky),
              K.box('window_left', (2.45, -2.1508, .36), (2.95, -2.135, 1.45), sky),
              K.box('window_right', (-.30, -2.1508, .36), (.62, -2.135, 1.45), sky)]
    parts += [K.box('sill', (-.50, -2.1508, .30), (3.10, -2.10, .3598), trim, .004, 1),
              K.box('screen', (-.02, -1.98, .40), (.62, -1.95, .80), K.material('rolltop_black', (.05, .05, .055), .4), .004, 1),
              K.box('screen_foot', (.25, -2.02, .2502), (.35, -1.92, .3998), K.material('rolltop_black', (.05, .05, .055), .4), .004, 1)]
    parts.append(K.box('basket', (1.95, -2.02, .0502), (2.30, -1.84, .20), K.material('rolltop_basket', (.30, .15, .08), .9), .02, 2))
    parts.append(K.box('orange_cloth', (1.72, -1.98, .0502), (1.94, -1.80, .10), K.material('rolltop_orange_cloth', (.72, .38, .16), .95), .02, 2))
    # door and frames the second camera sees
    parts += [K.box('door', (1.15, 2.860, ground+.0002), (1.90, 2.9008, 1.35), trim, .004, 1),
              K.box('door_frame', (1.07, 2.880, ground+.0002), (1.1498, 2.9008, 1.42), K.material('rolltop_trim_dark', (.70, .69, .66), .6)),
              K.box('door_far', (3.260, .80, ground+.0002), (3.2998, 1.70, 1.35), trim, .004, 1)]
    gilt, art = K.material('rolltop_gilt', (.42, .27, .12), .45), K.material('rolltop_print_art', (.72, .69, .60), .8)
    for i, (x, z) in enumerate(((.10, .30), (.10, .72), (.50, .36), (.50, .68))):
        parts += [K.box(f'frame_{i}', (x, 2.880, z), (x+.24, 2.9008, z+.24), gilt, .003, 1),
                  K.box(f'art_{i}', (x+.03, 2.8780, z+.03), (x+.21, 2.8798, z+.21), art)]
    return parts


def _slat_chair(m, seat):
    parts = [K.box('seat', (-.22, -.22, .42), (.22, .21, .47), seat, .012, 3)]
    parts += [K.box(f'leg_{i}', (x-.018, y-.018, 0), (x+.018, y+.018, .4198), m, .003,
                    1) for i, (x, y) in enumerate(((-.19, -.19), (.19, -.19), (-.19, .18), (.19, .18)))]
    parts += [K.box(f'post_{i}', (x-.018, .212, .40), (x+.018, .245, .94), m, .004, 1) for i, x in enumerate((-.19, .19))]
    parts += [K.box('crest', (-.23, .211, .9402), (.23, .246, 1.0), m, .008, 2), K.box('low_rail', (-.1718, .216, .52), (.1718, .240, .56), m, .003, 1)]
    return parts+[K.box(f'slat_{i}', (x-.022, .220, .5602), (x+.022, .236, .9398), m, .002, 1) for i, x in enumerate((-.11, 0, .11))]


@K.model
def dining_chair():
    """Old dining chair of dark wood with three slats, its back at +y, standing on z = 0."""
    return _slat_chair(_mahogany(), K.material('rolltop_seat', (.40, .36, .27), .95))
