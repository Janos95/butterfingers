"""a drawer beside a fridge, knobs of stoves and washing machines, taps."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


def _png(path, a):
    from PIL import Image
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)
    return path


# The dark kitchen of 4 December 2023 (TRI): x to the wall, y to the left along it, z = 0 the top of the counter; origin: the middle of the tap's foot.
def _slate(path, w=1024, h=512):
    rng = np.random.default_rng(111)
    a, k = np.zeros((h, w, 3)), 64                        # bricks 128 x 64 px = 150 x 75 mm
    tones = np.array([[62, 58, 52], [48, 50, 54], [78, 66, 52], [70, 52, 48], [44, 46, 44], [86, 78, 64], [58, 48, 50]])
    for i in range(h//k):
        for j in range(w//128+1):
            t = tones[rng.integers(7)]*rng.uniform(.8, 1.15)
            x0 = j*128-(i % 2)*64
            a[i*k:(i+1)*k, max(0, x0):max(0, x0+128)] = t
    n = rng.normal(size=(h//8, w//8))
    a *= 1+.10*np.kron(n, np.ones((8, 8)))[..., None]
    a *= 1+.05*rng.normal(size=(h, w, 1))
    for i in range(h//k):
        a[i*k:i*k+3] = (40, 38, 35)
        a[i*k:(i+1)*k, (np.arange(0, w, 128)+(64 if i % 2 else 0))[:, None] % w+np.arange(3)] = (40, 38, 35)
    return _png(path, a)


def _dark_stone(path, n=512):
    rng = np.random.default_rng(112)
    a = np.zeros((n, n))
    for s, g in ((4, .5), (16, .35), (64, .25)):
        q = rng.normal(size=(n//s, n//s))
        a += g*np.kron(q, np.ones((s, s)))
    a = sum(np.roll(a, (i, j), (0, 1)) for i in range(-2, 3) for j in range(-2, 3))/25
    return _png(path, np.array([50, 52, 44.])*(1+.75*a[..., None])+np.array([10, 9, 5.]))


def _garden(path, w=768, h=512):
    rng = np.random.default_rng(113)
    a = np.zeros((h, w))
    for s, g in ((64, .6), (16, .4), (8, .3)):
        a += g*np.kron(rng.normal(size=(h//s, w//s)), np.ones((s, s)))
    a = sum(np.roll(a, (i, j), (0, 1)) for i in range(-6, 7, 3) for j in range(-6, 7, 3))/25
    return _png(path, np.array([196, 226, 226.])+a[..., None]*np.array([60, 34, 44.]))


@K.model
def dark_tap(open_=16.4, most=27.):
    """Dark bronze sink tap: a column, a high curved spout and one lever on top. `lever`: degrees above shut (0, the stop below), starts `open_`."""
    bronze, shine = K.material('dark_sink_bronze', (.115, .10, .095), .28, .75), K.material('dark_sink_bronze_rim', (.30, .20, .13), .25, .85)
    col = K.revolve('column', [(0, .0003), (.0290, .0003), (.0290, .006), (.0245, .012), (.0235, .060), (.0235, .118),
                               (.0250, .121), (.0250, .125), (.0235, .128), (.0235, .198), (.0275, .203), (.0275, .209),
                               (.0240, .212), (.0222, .234), (.0195, .2375), (0, .2385)], bronze, 56)
    K.paint(col, shine, lambda c, n: .2335 < c.z < .2376 and c.xy.length > .018)
    az = radians(166.5)
    w = lambda r, z: (r*cos(az), r*sin(az), z)
    pipe = K.smooth([w(.004, .150), w(.045, .184), w(.095, .232), w(.140, .262), w(.180, .270), (*w(.214, .258)[:2], .256), w(.232, .228), w(.235, .204)], 5)
    spout = K.sweep('spout', pipe, K.circle(.0112, 20), bronze, up=(-sin(az), cos(az), 0))
    parts = [K.join(col, spout), K.move(K.revolve('nose', [(0, 0), (.0135, 0), (.0135, .020), (.0115, .024), (0, .024)], bronze, 28), w(.2355, .180))]
    u = np.array([cos(radians(205.5)), sin(radians(205.5)), 0.])
    side, high = np.array([-u[1], u[0], 0.]), .213        # the ball in the column about which it tips
    line = K.smooth([(-.002, .2500), (.012, .2580), (.034, .2700), (.060, .2815), (.086, .2905), (.112, .2965)], 4)
    line = [np.array(p) for p in line]
    loops = []
    for i, p in enumerate(line):
        d = line[min(i+1, len(line)-1)]-line[max(i-1, 0)]
        d = d/np.linalg.norm(d)
        f = i/(len(line)-1)
        a = np.interp(f, (0, .12, .45, .8, .97, 1), (.0060, .0110, .0070, .0100, .0112, .0095))
        b = np.interp(f, (0, .12, .45, .8, 1), (.0045, .0085, .0052, .0045, .0032))
        nrm = np.array([-d[1], d[0]])
        loops.append([tuple(u*(p[0]+nrm[0]*b*s)+side*a*c+np.array([0, 0, p[1]-high+nrm[1]*b*s])) for c, s in K.circle(1., 20)])
    lever = K.loft('lever', loops, bronze)
    axis = np.cross(u, [0, 0, 1.])
    joints = dict(lever=K.hinged(lever, (0, 0, high), (0., radians(most)), radians(open_), tuple(float(q) for q in axis)))
    lever.name = 'lever'
    return parts+[lever], joints


@K.model
def dark_sink(ground=-.86):
    """Counter of dark stone with a white sink let in from below, wall of slate, window with sill, plants and soap on it, a small tap and a sprayer beside the place of the tap; the dark room round it."""
    stone = K.material('dark_sink_stone', rough=.16, image=_dark_stone(K.TEX/'dark_sink_stone.png'))
    slate = K.material('dark_sink_slate', rough=.65, image=_slate(K.TEX/'dark_sink_slate.png'))
    white, sill = K.material('dark_sink_ceramic', (.84, .82, .76), .2), K.material('dark_sink_sill', (.80, .80, .78), .4)
    steel, bronze = K.material('dark_sink_steel', (.62, .62, .62), .25, .9), K.material('dark_sink_bronze', (.115, .10, .095), .28, .75)
    wood, dark = K.material('dark_sink_redwood', (.16, .070, .050), .45), K.material('dark_sink_wall_dark', (.22, .19, .16), .85)
    floor, cloth = K.material('dark_sink_oak', (.50, .29, .15), .4), K.material('dark_sink_curtain', (.055, .050, .070), .9)
    f, W, L, Rr = -.550, .055, 1.70, -1.60
    top = K.extrude('counter', [(f, Rr), (W-.0004, Rr), (W-.0004, L), (f, L)], -.030, 0, stone, .004, 2)
    x0, x1, y0, y1 = -.445, -.068, -.315, .290
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .045, 8), -.1, .1, stone))
    parts = [K.box_uv(top, .6)]
    ring = lambda d, z, r: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts.append(K.loft('sink', [ring(.034, -.2352, .030), ring(.002, -.21, .04), ring(-.012, -.05, .05),
                                 ring(-.012, -.0306, .05), ring(.0, -.0306, .045), ring(.004, -.06, .045),
                                 ring(.012, -.19, .040), ring(.022, -.214, .035), ring(.045, -.222, .030)], white))
    parts.append(K.move(K.revolve('drain', [(0, 0), (.042, 0), (.044, .002), (.040, .003), (.030, .001), (0, .001)], steel, 40), (-.262, -.030, -.2218)))
    # a wire basket at the sink's back wall with sponge and scourer
    parts += [K.box('basket', (-.122, -.262, -.105), (-.082, -.130, -.102), steel, .001, 1)]+[K.sweep(f'wire_{i}',
                    [(-.082, y, -.103), (-.082, y, -.060)], K.circle(.0011, 6), steel,
                    (1, 0, 0)) for i, y in enumerate(np.linspace(-.258, -.134, 7))]
    parts += [K.sweep(f'rail_{i}', [(x, -.262, -.0590), (x, -.130, -.0590)], K.circle(.0013, 6), steel, (0, 0, 1)) for i, x in enumerate((-.122, -.082))]
    parts += [K.box('sponge', (-.128, -.262, -.0570), (-.078, -.180, -.040),
                    K.material('dark_sink_sponge', (.86, .80, .04), .9), .006,
                    2), K.move(K.revolve('scourer', [(0, 0), (.026, 0), (.026, .018), (0, .018)], K.material('dark_sink_under', (.08, .08, .085), .6), 24),
                    (-.101, -.150, -.1018))]
    # wall: slate up to the sill, window above it between y -.52 and .33
    a, b, s = -.520, .330, .272
    sheet = lambda n, lo, hi: K.box_uv(K.box(n, lo, hi, slate), 1.2)
    parts += [sheet('splash', (W, Rr, .0002), (W+.012, L, s-.0002)), sheet('splash_r', (W, Rr, s), (W+.012, a-.10, .46)),
              sheet('splash_l', (W, b+.10, s), (W+.012, L, .46))]
    parts += [K.box('sill', (W-.018, a-.03, s), (W+.150, b+.03, s+.018), sill, .003, 2)]
    parts += [K.box('jamb_r', (W, a-.0998, s+.0182), (W+.150, a, 1.20), sill, .002, 1),
              K.box('jamb_l', (W, b, s+.0182), (W+.150, b+.0998, 1.20), sill, .002, 1),
              K.box('head', (W, a+.0002, 1.12), (W+.150, b-.0002, 1.20), sill),
              K.box('mullion', (W+.105, -.105, s+.0182), (W+.140, -.065, 1.1198), sill, .002, 1)]
    garden = K.box('garden', (W+.1505, a-.09, s-.01), (W+.156, b+.09, 1.20),
                   K.material('dark_sink_garden', rough=.9, image=_garden(K.TEX/'dark_sink_garden.png'), emit=3.))
    K.fit_uv(garden, (b+.09, s), (a-.09, 1.20), (1, 2))
    parts.append(garden)
    parts += [K.box('wall_above', (W+.0002, Rr, 1.2002), (W+.10, L, 1.55), dark),
              K.box('wall_r', (W+.0122, Rr, s), (W+.10, a-.1000, 1.20), dark),
              K.box('wall_l', (W+.0122, b+.1000, s), (W+.10, L, 1.20), dark),
              K.box('wall_low', (W+.0122, Rr, ground), (W+.10, L, s-.0002), dark)]
    for i, (p, q) in enumerate(((-.790, -.525), (.345, .600))):
        n = 40
        ys = np.linspace(p, q, n)
        front, back = [(W-.030-.011*sin(24*pi*k/n), y) for k, y in enumerate(ys)], [(W-.006, y) for y in ys]
        parts.append(K.extrude(f'curtain_{i}', back+front[::-1], .140 if i == 0 else .02, 1.30, cloth))
    # on the sill
    z = s+.0182
    pot = lambda n, x, y, r, h: K.move(K.revolve(n, [(0, 0), (.80*r, 0), (r, h), (.92*r, h), (.90*r, h-.012), (0, h-.012)],
            K.material('dark_sink_pot', (.80, .79, .77), .5), 40), (x, y, z))
    leaf_mat = K.material('dark_sink_leaf', (.22, .42, .20), .6)
    parts += [pot('pot_big', W+.070, .195, .060, .105), pot('pot_small', W+.066, -.022, .034, .060)]
    rng = np.random.default_rng(7)
    for name, (x, y, h0), n, reach, up, size in (('plant_big', (W+.070, .195, z+.090), 26, .060, .12, .017),
            ('plant_small', (W+.066, -.022, z+.045), 9, .045, .07, .014)):
        stems = None
        for k in range(n):
            t, q, e = rng.uniform(0, 2*np.pi), rng.uniform(.3, 1.)*reach, rng.uniform(.35, 1.)*up
            tip = np.array([x+q*.75*cos(t), y+q*sin(t), h0+e])
            tip[0] = min(tip[0], W+.128)
            stem = K.sweep(f's{k}', [(x, y, h0), tuple(np.array([x, y, h0])*.4+tip*.6+np.array([0, 0, .01])), tuple(tip)],
                           K.circle(.0013, 5), leaf_mat, (1, 0, 0))
            leaf = K.move(K.revolve('l', [(0, -.0014), (size*.75, -.0008), (size, 0), (size*.75, .0008), (0, .0014)], leaf_mat, 10),
                          tuple(tip), tuple(rng.uniform(-45, 45, 3)))
            leaf.name, stem.name = f'{name}_leaf_{k}', f'{name}_stem_{k}'
            parts += [stem, leaf]
    label = K.revolve('soap', [(0, 0), (.0300, 0), (.0320, .004), (.0320, .078), (.0240, .090), (.0125, .096),
                               (.0125, .110), (.0040, .112), (.0040, .132), (.0110, .133), (.0110, .140),
                               (0, .141)], K.material('dark_sink_soap', (.86, .84, .78), .3), 40)
    K.paint(label, K.material('dark_sink_label', (.86, .60, .30), .5), lambda c,
            n: .012 < c.z < .066 and c.xy.length > .031)
    K.paint(label, bronze, lambda c, n: c.z > .097)
    parts += [K.move(label, (W+.060, .088, z)),
              K.box('cloth_blue', (W+.020, -.250, z), (W+.095, -.120, z+.006), K.material('dark_sink_blue', (.35, .62, .80), .8), .002, 1)]
    # beside the tap: the sprayer; further left a bottle, a kettle on a tray
    parts.append(K.move(K.revolve('sprayer', [(0, .0003), (.020, .0003), (.020, .005), (.0135, .010), (.0125, .045),
            (.0150, .070), (.0165, .100), (.0120, .112), (0, .114)], bronze, 32), (.004, -.105, 0)))
    parts += [K.move(K.revolve('can', [(0, .0003), (.030, .0003), (.030, .160), (.028, .165), (.028, .195), (0, .196)],
                               K.material('dark_sink_can', (.62, .66, .30), .4), 32), (-.110, .500,
                               0)), K.move(K.revolve('kettle',
                               [(0, .0003), (.085, .0003), (.085, .020), (.075, .150), (.050, .200), (0, .210)], steel,
                               40), (-.110, 1.30, 0)),
              K.box('board', (.020, 1.10, .0003), (.045, 1.55, .32), K.material('dark_sink_grey', (.42, .42, .42), .4,
                              .5), .003, 1), K.move(K.revolve('lime_cup',
                              [(0, .0003), (.030, .0003), (.040, .095), (.0375, .095), (.028, .004), (0, .004)],
                              K.material('dark_sink_lime', (.68, .88, .10), .35), 36), (-.330, -1.000, 0))]
    # below the counter and the room
    parts += [K.box('cabinet', (f+.030, Rr, ground+.09), (f+.050, L, -.0302), wood),
              K.box('kick', (f+.080, Rr, ground+.0002), (f+.100, L, ground+.0898), dark)]
    parts += [K.box(f'door_{i}', (f+.012, y+.004, ground+.12), (f+.0298, y+.446, -.050), wood, .002, 1) for i, y in enumerate(np.arange(Rr+.02, L-.45, .45))]
    parts += [K.box('upper_r', (-.290, Rr, .52), (W-.0002, -.84, 1.30), wood, .002, 1),
              K.box('upper_l', (-.290, .72, .52), (W-.0002, L, 1.30), wood, .002, 1)]
    X, H = -2.6, 1.55
    parts += [K.box('floor', (X-.1, Rr-.1, ground-.08), (W+.1, L+.1, ground), floor),
              K.box('ceiling', (X-.1, Rr-.1, H), (W+.1, L+.1, H+.08), K.material('dark_sink_ceiling', (.60, .57, .52), .85)),
              K.box('wall_front', (X-.1, Rr-.1, ground), (X, L+.1, H), dark),
              K.box('side_r', (X, Rr-.1, ground), (W+.1, Rr-.0002, H), dark),
              K.box('side_l', (X, L+.0002, ground), (W+.1, L+.1, H), dark)]
    lamp = K.material('dark_sink_lamp', (1., .97, .91), .5, emit=9.)
    parts += [K.box('lamp_0', (-1.0, -.55, H-.03), (-.5, .45, H-.001), lamp), K.box('lamp_1', (-2.2, -.5, H-.03), (-1.5, .6, H-.001), lamp)]
    return parts


@K.model
def dark_rack(long=.440, deep=.270):
    """Dish rack with a steel front, one fixed piece: origin the corner at sink and front, x to the wall, y NEGATIVE along the counter, z = 0 the counter. In it a purple cup upright, orange ones lying, a box for cutlery."""
    grey, steel = K.material('dark_sink_tray', (.17, .18, .22), .5), K.material('dark_sink_steel', (.62, .62, .62), .25, .9)
    wire = K.material('dark_sink_wire', (.70, .70, .70), .25, .9)
    tray = K.extrude('tray', K.rounded_rect((0, -long), (deep, 0), .025, 6), .0003, .030, grey, .003, 2)
    K.cut(tray, K.extrude('in', K.rounded_rect((.006, -long+.006), (deep-.006, -.006), .020, 6), .008, .05, grey))
    parts = [tray, K.box('front', (.006, -long+.02, .0502), (.009, -.030, .1310), steel, .001, 1),
             K.box('back', (deep-.012, -long+.02, .0302), (deep-.008, -.030, .150), grey, .001, 1)]
    q = K.circle(.0021, 8)
    for i, z in enumerate((.050, .088, .134)):
        pts = K.smooth([(.012, -.034, z), (.018, -.012, z), (.040, -.008, z), (deep-.040, -.008, z), (deep-.022, -.012, z), (deep-.018, -.034, z)], 4)
        parts.append(K.sweep(f'end_{i}', pts, q, wire, (0, 0, 1)))
    parts += [K.sweep(f'post_{i}', [(x, -.0128, .0085), (x, -.0128, .138)], q, wire, (1, 0, 0)) for i, x in enumerate(np.linspace(.045, deep-.045, 6))]
    parts += [K.sweep(f'floor_{i}', [(.014, y, .034), (deep-.016, y, .034)], K.circle(.0018, 8), wire,
                      (0, 0, 1)) for i, y in enumerate(np.linspace(-.045, -long+.06, 16))]
    parts += [K.box(f'peg_{i}', (x-.014, -.0045, .080), (x+.014, .0035, .142),
                    K.material('dark_sink_peg', (.27, .28, .32), .6), .0035,
                    3) for i, x in enumerate(np.linspace(.045, deep-.045, 5))]
    box = K.box('cutlery', (.020, -long+.012, .037), (deep-.030, -long+.075, .165), grey, .004, 2)
    K.cut(box, K.box('hollow', (.024, -long+.016, .045), (deep-.034, -long+.071, .2), grey))
    parts.append(box)
    cup = lambda n, m: K.revolve(n, [(0, 0), (.029, 0), (.0405, .100), (.0380, .100), (.027, .004), (0, .004)], m, 40)
    parts += [K.move(cup('cup_purple', K.material('dark_sink_purple', (.42, .16, .74), .35)), (.150, -.078, .0365)),
              K.move(cup('cup_orange', K.material('dark_sink_orange', (.90, .33, .05), .35)), (.052, -.068, .0790), (0, 96, 0))]
    return parts
