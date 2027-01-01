"""Tables with many things. IRIS counter (DROID IRIS+938130c4+2023-07-10-16h-24m-35s), AUTOLab number board (AUTOLab+9aed6d7a+2023-11-07-14h-47m-43s)."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.ring_sorting_lab import ORANGE, _ring
from models.pencil_pear_and_fries import wooden_disc                    # noqa: F401  (the same toy, another day)

RED = (.78, .12, .01)


@K.model
def salt_grinder(height=.137):
    """Salt grinder: a straight bottle with a white filling and a red paper label, on it a clear crown that widens upwards (drawn pale and solid). 50.4 mm wide where the jaws hold it; points every 5 mm there."""
    white, red, pale, paper = (K.material(f'seasonings_{n}', c, q) for n, c, q in (('salt', (.86, .85, .83), .4),
            ('label', (.55, .06, .06), .5), ('crown', (.74, .80, .86), .12), ('print', (.88, .86, .82), .6)))
    body = [(0, .0012), (.0150, .0012), (.0162, 0), (.0182, .0010), (.0195, .0040), (.0195, .0150), (.0195, .0300),
            (.0195, .0450), (.0195, .0600), (.0195, .0720), (.0188, .0800), (.0186, .0860)]
    crown = [(.0200, .0862), (.0212, .0920), (.0226, .0980), (.0240, .1040), (.0249, .1090), (.0252, .1130), (.0252, .1170),
             (.0252, .1210), (.0252, .1250), (.0251, .1300), (.0247, .1345), (.0236, height), (.0205, height),
             (.0195, height-.0040), (0, height-.0040)]
    ob = K.revolve('grinder', body+crown, white, 40)
    K.paint(ob, pale, lambda c, n: c.z > .0861)
    K.paint(ob, red, lambda c, n: .015 < c.z < .060 and np.hypot(c.x, c.y) > .0185)
    K.paint(ob, paper, lambda c, n: .030 < c.z < .060 and np.hypot(c.x, c.y) > .0185 and c.x > .016)
    return [ob]


@K.model
def spice_bottle(r=.0215, length=.142):
    """Brown spice bottle with a white screw cap and an orange label; stands on z = 0."""
    brown, white = K.material('seasonings_spice', (.20, .10, .055), .2), K.material('seasonings_cap', (.88, .86, .80), .45)
    orange = K.material('seasonings_spice_label', (.66, .30, .10), .5)
    z = length-.026
    ob = K.revolve('spice', [(0, .001), (r-.004, .001), (r-.003, 0), (r-.0008, .0012), (r, .004), (r, .020), (r, .040),
                             (r, .060), (r, z-.016), (r-.0008, z-.011), (.0165, z-.003), (.0165, z), (.0188, z+.0004),
                             (.0190, z+.002), (.0190, length-.0016), (.0178, length), (0, length)], brown, 36)
    K.paint(ob, white, lambda c, n: c.z > z+.0001)
    K.paint(ob, orange, lambda c, n: .020 < c.z < .060 and np.hypot(c.x, c.y) > r-.002 and c.y < -.004)
    return [ob]


def _shell(name, outside, wall, floor, mat, n=56):
    """A round bowl from its outer line (r, z), from the foot to the rim."""
    o = [np.array(p, float) for p in outside]
    inner = []
    for i, p in enumerate(o[1:], 1):
        a, b = o[i-1], o[min(i+1, len(o)-1)]
        t = (b-a)/np.linalg.norm(b-a)
        inner.append(p+wall*np.array([-t[1], t[0]]))
    inner = [q for q in inner if q[1] > floor+.0015]
    inner[-1][1] = o[-1][1]
    return K.revolve(name, [(0, .0008), (o[0][0]-.006, .0008),
                            (o[0][0]-.004, 0)]+[tuple(p) for p in o]+[tuple(q) for q in inner[::-1]]+[(o[0][0]-.004, floor),
                            (0, floor)], mat, n)


@K.model
def seasonings_steel_bowl(r=.0970, height=.1220):
    """Deep mixing bowl of brushed steel with a flat foot, 19 cm wide and 12 cm high; wall 1.8 mm."""
    line = [(.0420, 0), (.0540, .0060), (.0655, .0150), (.0760, .0280), (.0835, .0430), (.0885, .0600), (.0918, .0780),
            (.0940, .0960), (.0955, .1120), (r, height)]
    return [_shell('steel_bowl', line, .0018, .0022, K.material('seasonings_bowl_steel', (.50, .49, .48), .28, .85), 64)]


@K.model
def seasonings_pale_bowl(r=.0852, height=.0650):
    """Plain pale grey bowl, 17 cm wide."""
    line = [(.0370, 0), (.0480, .0050), (.0600, .0140), (.0700, .0260), (.0775, .0390), (.0825, .0520), (r, height)]
    return [_shell('pale_bowl', line, .0034, .0044, K.material('seasonings_pale_bowl', (.80, .78, .77), .4))]


@K.model
def seasonings_green_bottle(height=.2515):
    """Big drinking bottle: clear with green water, light green dots, a green foot and a green cap."""
    water, green, dots, clear = (K.material(f'seasonings_{n}', c, q) for n, c, q in (('water', (.13, .36, .18), .15),
            ('green', (.03, .50, .16), .35), ('dots', (.42, .75, .25), .3), ('clear', (.50, .60, .55), .1)))
    r = .0425
    line = [(0, .002), (.034, .002), (.036, 0), (.0405, .002), (r, .006), (r, .043),
            (.0418, .0445)]+[(.0418, z) for z in np.linspace(.050, .172, 26)]+[(.0405, .182), (.0370, .194), (.0300, .206),
            (.0215, .215), (.0170, .221), (.0170, .2250), (.0204, .2256), (.0208, .2280), (.0208, height-.002),
            (.0190, height), (0, height)]
    ob = K.revolve('green_bottle', line, water, 64)
    K.paint(ob, green, lambda c, n: c.z < .044 or c.z > .2252)
    K.paint(ob, clear, lambda c, n: .172 < c.z < .2252)

    def dot(c, n):
        a = np.arctan2(c.y, c.x)
        for z, q, k in ((.085, .0105, 10), (.110, .0125, 8), (.145, .0185, 6)):
            u = (a*k/2/pi+z*40) % 1-.5
            if np.hypot(u*2*pi*.0418/k, c.z-z) < q:
                return True
        return False
    K.paint(ob, dots, dot)
    return [ob]


@K.model
def seasonings_counter(ground=-.853, h=1.45, low=0.):
    """The long stone counter of long_counter without the things on it that stood there otherwise. low: how much lower the stove's top is than there."""
    from models.stone_counter import long_counter
    away = ('pan', 'towel', 'white_cup', 'pot', 'cream', 'green', 'salt', 'jar', 'soap')
    keep = []
    for ob in long_counter(ground, h):
        if any(ob.name == a or ob.name.startswith(a+'_') and a not in ('white_cup',) for a in away):
            import bpy
            bpy.data.objects.remove(ob)
        else:
            if low and (ob.name == 'stove' or ob.name.startswith(('ring_', 'coil_'))):
                K.move(ob, (0, 0, -low))
            keep.append(ob)
    return keep


@K.model
def seasonings_counter_things():
    """What else stood on the counter and is not touched: cream flask, paper cup, a cloth, a steel pan with oats, cup on a saucer, two soap bottles, a wooden spatula. x, y of the arm's base, z = 0 the stone."""
    cream, dark, white, steel, oats, wood = (K.material(f'seasonings_{n}', c, q,
            m) for n, c, q, m in (('cream', (.80, .66, .42), .45, 0), ('band', (.12, .11, .10), .5, 0),
            ('paper', (.87, .86, .84), .6, 0), ('pan', (.55, .54, .52), .15, .9), ('oats', (.60, .42, .20), .9, 0),
            ('spatula', (.30, .15, .06), .55, 0)))
    out = [K.move(K.revolve('flask', [(0, 0), (.043, 0), (.045, .003), (.045, .185), (.040, .205), (.030, .225), (0, .225)], cream, 40), (.905, .098, .0004)),
           K.move(K.revolve('flask_band', [(0, .2252), (.0295, .2252), (.0295, .229), (0, .229)], dark, 32), (.905, .098, .0004)),
           K.move(K.revolve('flask_cap', [(0, .2292), (.0310, .2292), (.0310, .250), (.0250, .254), (.0150, .256), (.0150, .272), (0, .272)], cream, 32),
                  (.905, .098, .0004)),
           K.sweep('flask_loop', [(.872, .098, .240), (.858, .100, .236), (.852, .101, .215), (.856, .100, .195)], K.circle(.004, 10), cream, (0, 1, 0)),
           K.move(K.revolve('paper_cup', [(0, .002), (.031, .002), (.031, 0), (.033, 0), (.0425, .143), (.0440, .1445),
                                          (.0425, .146), (.0410, .1445), (.0312, .006),
                                          (0, .006)], white, 48), (.7535, .2410, .0004))]
    pan = K.revolve('pan',
                    [(0, 0), (.060, 0), (.092, .022), (.118, .050), (.128, .060), (.1265, .0615), (.116, .052), (.090, .0245), (.059, .0025), (0, .0025)],
                    steel, 72)
    out += [K.move(pan, (.866, -.339, .0004)),
            K.move(K.revolve('oats', [(0, .0027), (.050, .0027), (.0560, .0070), (.030, .0150), (0, .0180)], oats, 32), (.866, -.339, .0004))]
    out += [K.move(K.revolve('saucer', [(0, 0), (.040, 0), (.072, .012), (.071, .014), (.040, .003), (0, .003)], white, 48), (.760, .362, .0004)),
            K.move(K.revolve('small_bowl',
                             [(0, .0032), (.024, .0032), (.045, .030), (.054, .056), (.0515, .056), (.043, .032), (.023, .0062), (0, .0062)],
                             white, 48), (.760, .362, .0004)),
            K.move(K.revolve('small_oats', [(0, .0068), (.0230, .0068), (.0400, .0300), (0, .0360)], oats, 32), (.760, .362, .0004))]
    violet, clear = K.material('seasonings_violet', (.24, .16, .32), .25), K.material('seasonings_pump', (.72, .70, .72), .3)
    out += [K.move(K.revolve('soap', [(0, 0), (.029, 0), (.030, .003), (.030, .080), (.024, .100), (0, .100)], violet,
                             36), (.935, .245, .0004)), K.move(K.revolve('soap_pump',
                             [(0, .1002), (.018, .1002), (.018, .118), (.007, .120), (.007, .135), (.014, .137), (.014, .148), (0, .148)],
                             clear, 28), (.935, .245, .0004)),
            K.move(K.revolve('dish_soap', [(0, 0), (.024, 0), (.025, .003), (.025, .075), (.013, .095), (0, .095)],
                             K.material('seasonings_dish_soap', (.75, .60, .10), .3), 32), (.975, .190,
                             .0004)), K.move(K.revolve('dish_cap', [(0, .0952), (.0135, .0952), (.0135, .118), (0, .118)],
                             white, 28), (.975, .190, .0004))]
    # the spatula's blade between the bowls
    out.append(K.extrude('spatula', [(.478, .138), (.496, .084), (.553, .104), (.540, .140)], .0004, .0044, wood, .001, 1))
    # the cloth: a low heap of folds between the bowl, the cups and the place where the grinder ends
    cloth, blue = K.material('seasonings_cloth', (.60, .60, .58), .95), K.material('seasonings_cloth_blue', (.33, .47, .47), .95)
    loops, n, m = [], 26, 34
    for i in range(n+1):
        s = i/n
        x, y, w = .700+.150*s, .205-.055*s, .012+.062*sin(pi*min(1., .12+.80*s))
        row = []
        for j in range(m):
            t = 2*j/(m-1)-1
            top = .004+max(0, .062*sin(pi*(.05+.9*s))*(1-t*t)+.006*sin(8*t+5*s)*(1-t*t))
            row.append((x+.35*w*t, y+w*t, top))
        loops.append(row+[(a, b, .0004) for a, b, _ in row[::-1]])
    heap = K.loft('cloth', loops, cloth)
    K.paint(heap, blue, lambda c, k: sin(60*c.x+35*c.y) > .75)
    return out+[heap]


@K.model
def wide_disc(rgb=RED):
    """Disc of the counting toy: 40 mm wide, 9.7 mm thick, a 9 mm hole; lying."""
    return [_ring('disc', rgb, .0195, .0045, .0097)]


@K.model
def table_toys():
    """What lies on the number board's table and is not touched: five discs, a stack of two yellow ones, a green block, a tray with four windows and a yellow block in it, scissors, a T-shaped key, a blue carton. x, y of the arm's base, z = 0 the table."""
    e = .0003
    out = [K.move(_ring(f'red_{i}', RED, .0200, .0045, .0097), (x, y, e)) for i, (x, y) in enumerate(((.4720, -.1080), (.5130, -.1880), (.5420, -.2190)))]
    out += [K.move(_ring(f'orange_{i}', ORANGE, .0200, .0045, .0097), (x, y, e)) for i, (x, y) in enumerate(((.5460, -.1140), (.4400, -.1400)))]
    out += [K.move(_ring(f'yellow_{i}', (.86, .78, .03), .0200, .0045, .0097), (.5170+.003*i, -.0380, e+.0099*i)) for i in range(2)]
    teal = K.material('seasonings_teal', (.10, .36, .30), .6)
    out.append(K.move(K.box('green_block', (-.0150, -.0150, 0), (.0150, .0150, .0390), teal, .0012, 2), (.6430, .0600, e), (0, 0, 20)))
    pale, yellow = K.material('seasonings_tray', (.82, .72, .52), .6), K.material('seasonings_yellow', (.90, .82, .03), .5)
    tray = K.box('tray', (-.108, -.0255, 0), (.108, .0255, .0165), pale, .0012, 2)
    for i in range(4):
        K.cut(tray, K.extrude(f'window_{i}', K.rounded_rect((-.094+.050*i, -.018), (-.056+.050*i, .018), .003, 3), .004, .05, pale))
    out += [K.move(tray, (.5240, .0900, e), (0, 0, 57.)),
            K.move(K.box('yellow_in_tray', (-.014, -.007, 0), (.014, .007, .028), yellow, .001, 1), (.4850, .0180, .0045), (0, 0, 57.))]
    out.append(K.move(K.box('yellow_block', (-.014, -.014, 0), (.014, .014, .012), yellow, .001, 1), (.6000, .0400, e), (0, 0, 35)))
    # scissors, half open: two bows and two blades
    red, steel = K.material('seasonings_scissor_red', (.80, .13, .06), .4), K.material('seasonings_blade', (.45, .45, .46), .3, .8)
    a, b = np.array([.7130, -.2960]), np.array([.6520, -.3380])
    u = (b-a)/np.linalg.norm(b-a)
    v = np.array([-u[1], u[0]])
    P = lambda s, t, z=.006: (*(a+s*u+t*v), z)
    out.append(K.extrude('blades', [P(-.010, -.011)[:2], P(.090, -.002)[:2], P(.092, .002)[:2], P(-.010, .011)[:2]][::1], .002, .0065, steel))
    for k, (t, w) in enumerate(((-.026, .017), (.022, .017))):
        ring = [P(-.055+.038*cos(q), t+w*sin(q)) for q in np.linspace(0, 2*pi, 25)[:-1]]
        ring = ring+[ring[0]]
        out.append(K.sweep(f'bow_{k}', ring, K.circle(.0052, 10), red, (0, 0, 1)))
    out.append(K.extrude('neck', [P(-.022, -.022)[:2], P(.002, -.010)[:2], P(.002, .010)[:2], P(-.022, .018)[:2]], .0066, .0115, red))
    # the T-shaped key
    out += [K.sweep('key_grip', [(.4850-.030, .2360-.022, .012), (.4850+.030, .2360+.022, .012)], K.circle(.0110, 14),
                    K.material('seasonings_key_orange', (.90, .25, .04), .45), (0, 0, 1)),
            K.sweep('key_shaft', [(.4925, .2262, .012), (.5700, .1700+.050, .004)], K.circle(.0030, 10), steel, (0, 0, 1))]
    blue, print_ = K.material('seasonings_carton', (.055, .055, .26), .5), K.material('seasonings_carton_print', (.03, .03, .06), .3)
    out += [K.move(K.box('carton', (-.087, -.078, 0), (.087, .078, .133), blue, .001, 1), (.8160, .0980, e), (0, 0, -65.)),
            K.move(K.box('carton_print', (-.045, -.0786, .035), (.050, -.0781, .105), print_), (.8160, .0980, e), (0, 0, -65.))]
    return out


def _bar(name, xs, half, mat, step=.005):
    """A closed bar along x; half(x) gives y0, y1, z0, z1 of its section, which has a point about every `step`."""
    loops = []
    n, m = 4, 5
    for x in xs:
        a, b, c, d = half(x)
        loops.append([(x, a+(b-a)*i/n, c) for i in range(n)]+[(x, b, c+(d-c)*i/m) for i in range(m)]+[(x, b-(b-a)*i/n,
                       d) for i in range(n)]+[(x, a, d-(d-c)*i/m) for i in range(m)])
    return K.loft(name, loops, mat)


@K.model
def seasonings_tongs(width=.0292, height=.0205, tips=(.022, .022, .028)):
    """Kitchen tongs, shut and lying on their side: two steel arms, black nylon scoops at +x, a pull ring at -x; 26 cm long, of one stiff piece. z = 0 is what they lie on."""
    steel, black = K.material('seasonings_tongs_steel', (.60, .60, .60), .28, .9), K.material('seasonings_tongs_black', tips, .4)
    w = width/2
    ob = _bar('tongs', np.arange(-.092, -.0449, .0052), lambda x: (-w, w, 0, height), steel)
    for s in (-1, 1):
        lo = lambda x: .0008+.0040*np.clip((x+.050)/.09, 0, 1)
        arm = _bar('arm', np.linspace(-.0500, .0520, 21), lambda x: (min(s*lo(x), s*w), max(s*lo(x), s*w), 0, height), steel)
        K.join(ob, arm)

        def scoop(x):
            u = (x-.046)/.081
            out = w+.0045*np.sin(np.pi*min(1, u*1.25))-.0060*max(0, u-.72)/.28
            top = height+.0010+.0125*np.sin(np.pi*min(.5, u*.9))-.0140*max(0, u-.75)/.25
            return min(s*.0006, s*out), max(s*.0006, s*out), .0006*(u > .02), top
        K.join(ob, _bar('scoop', np.linspace(.0460, .1270, 18), scoop, black))
    K.join(ob, K.extrude('tab', [(-.120, -.0050), (-.0900, -.0085), (-.0900, .0085), (-.120, .0050)], .0060, .0095, steel))
    K.join(ob, K.move(K.revolve('ring', [(.0085+.0036*np.cos(q), .0076+.0036*np.sin(q)) for q in np.linspace(0, 2*pi, 12, endpoint=False)], black, 28),
                      (-.1265, 0, 0)))
    K.join(ob, K.move(K.revolve('rivet', [(0, height-.001), (.0032, height-.001), (.0026, height+.0016), (0, height+.0022)], steel, 16), (-.070, -.002, 0)))
    ob.name = 'tongs'
    return [ob]


@K.model
def wood_spatula(length=.325, blade=.074, t=.0085):
    """Flat dark wooden spatula, lying; the blade's edge at +x, slanted, the handle's end at -x. Origin under its middle."""
    wood = K.material('seasonings_dark_wood', (.20, .085, .035), .55)
    a, b = length/2, blade/2
    up = K.smooth([(-a, .0095), (-a+.10, .0095), (.010, .0110), (.060, .0220), (.100, b-.004), (a-.018, b)], 5)
    low = K.smooth([(a+.006, -b+.004), (.100, -b+.002), (.060, -.0220), (.010, -.0110), (-a+.10, -.0095), (-a, -.0095)], 5)
    return [K.extrude('spatula', [tuple(p[:2]) for p in up]+[tuple(p[:2]) for p in low], 0, t, wood, .0015, 2)]


@K.model
def stove_end():
    """What the long counter's stove lacks when one stands before it: the slanted front with four knobs and the oven's handle, and two wire racks over the coils, 38 mm above the stone. In long_counter's coordinates."""
    enamel, steel = K.material('stove_enamel', (.020, .020, .022), .16), K.material('seasonings_rack', (.62, .61, .58), .25, .9)
    print_ = K.material('seasonings_knob_print', (.55, .55, .55), .5)
    y0, y1 = -1.592, -.836
    parts = [K.extrude('front', [(.3818, .0002), (.3440, -.0130), (.3240, -.0420), (.3300, -.0900), (.3818, -.0900)], y0, y1, enamel, .003, 2, axes='xzy'),
             K.box('oven', (.345, y0+.004, -.70), (.3816, y1-.004, -.0920), enamel, .004, 2)]
    parts.append(K.sweep('oven_handle', K.smooth([(.3448, y0+.05, -.130), (.310, y0+.06, -.126), (.295, (y0+y1)/2, -.124),
            (.310, y1-.06, -.126), (.3448, y1-.05, -.130)], 6), K.circle(.011, 14), enamel, up=(0, 0, 1)))
    for i, y in enumerate((-.915, -.985, -1.445, -1.515)):
        k = K.join(K.revolve(f'knob_{i}', [(0, 0), (.0225, 0), (.0215, .012), (0, .012)], enamel, 28),
                   K.box('grip', (-.0055, -.0210, .010), (.0055, .0210, .026), enamel, .002, 2))
        parts.append(K.move(K.move(k, rot=(0, -58, 0)), (.3335, y, -.0262)))
        parts.append(K.move(K.move(K.box('mark', (-.004, -.008, 0), (.004, .008, .0004), print_), rot=(0, -58, 0)), (.3532+.0010, y+.036, -.0052)))
    x0, x1, z = .4845, .955, .0345
    wire = lambda name, line, r=.0032: K.sweep(name, line, K.circle(r, 10), steel, up=(0, 0, 1) if abs(line[0][2]-line[-1][2]) < .02 else (0, 1, 0))
    for j, (a, b) in enumerate(((-1.235, -.918), (-1.560, -1.262))):
        parts += [wire(f'rack_{j}_a', [(x0, a, z), (x0, b, z)], .0035), wire(f'rack_{j}_b', [(x1, a, z), (x1, b, z)], .0035)]
        parts += [wire(f'rack_{j}_{i}', [(x0+.001, y, z), (x1-.001, y, z)], .0035 if i in (0, 6) else .0026) for i, y in enumerate(np.linspace(a, b, 7))]
        parts += [wire(f'rack_{j}_c{i}', [(x, a, z), (x, b, z)], .0026) for i, x in enumerate((.640, .800))]
        parts += [K.box(f'rack_{j}_leg_{i}', (x-.003, y-.003, .0004), (x+.003, y+.003, z-.001),
                        steel) for i, (x, y) in enumerate(((x0, a), (x0, b), (x1, a), (x1, b)))]
    return parts


@K.model
def stove_side_things():
    """What stands on the counter beside the stove and is not touched: hot-air fryer, a cloth, a blue and white silicone spatula under it, a paper cup, a patterned cup; a wide steel pan on the back coil. x, y of the arm, z = 0 the stone."""
    black, steel, dark, white, blue, cloth = (K.material(f'seasonings_s_{n}', c, q,
            m) for n, c, q, m in (('black', (.022, .022, .026), .35, 0), ('steel', (.42, .41, .39), .3, .85),
            ('dark', (.05, .05, .055), .2, 0), ('white', (.80, .79, .76), .5, 0), ('blue', (.06, .11, .19), .5, 0),
            ('cloth', (.62, .61, .60), .95, 0)))
    aqua = K.material('seasonings_cloth_aqua', (.25, .45, .52), .95)
    out = []
    # the fryer, its front towards -x in its own frame
    f = [K.extrude('fryer', [(0, 0), (.245, 0), (.250, .300), (.200, .335), (.060, .335), (-.006, .250)], -.122, .122, black, .012, 3, axes='xzy'),
         K.box('fryer_face', (-.0080, -.095, .030), (.0060, .095, .205), steel, .003, 2),
         K.box('fryer_grip', (-.055, -.062, .040), (-.0082, -.018, .190), steel, .006, 3),
         K.box('fryer_dial', (-.0105, -.095, .2060), (.0060, .095, .244), dark, .003, 2)]
    out += [K.move(p, (.728, .243, .0004), (0, 0, 18.8)) for p in f]
    out += [K.move(K.revolve('paper_cup', [(0, .002), (.026, .002), (.026, 0), (.028, 0), (.036, .085), (.034, .085), (.0262, .006), (0, .006)], white, 40),
                   (.612, .745, .0004)),
            K.move(K.revolve('dark_cup', [(0, 0), (.032, 0), (.036, .004), (.037, .110), (.034, .110), (.032, .006), (0, .006)], dark, 40),
                   (.968, .062, .0004))]
    pan = K.revolve('wide_pan',
                    [(0, 0), (.070, 0), (.100, .025), (.122, .052), (.134, .064), (.1325, .0655), (.120, .054), (.098, .0275), (.069, .0025), (0, .0025)],
                    steel, 72)
    out += [K.move(pan, (.880, -.262, .0392)), K.sweep('pan_spoon',
                   [(.900, -.250, .0480), (.850, -.200, .0900), (.800, -.150, .1300)],
                   K.oval(0, 0, .007, .004, .004, 2.2, 14), K.material('seasonings_spoon_wood', (.42, .24, .10), .6),
                   up=(0, 0, 1))]
    # the silicone spatula: white blade, blue handle that goes under the cloth
    out += [K.extrude('soft_blade', [(.5600, .2880), (.6350, .2360), (.6600, .2690), (.5800, .3200)], .0004, .0060, white, .001, 1),
            K.sweep('soft_handle', [(.5760, .3000, .0068), (.480, .390, .0068)], K.circle(.0062, 12), blue, up=(0, 0, 1))]
    loops, n, m = [], 26, 34
    for i in range(n+1):
        s = i/n
        x, y, w = .420+.225*s, .455+.090*s, .012+.085*sin(pi*min(1., .10+.82*s))
        row = []
        for j in range(m):
            t = 2*j/(m-1)-1
            row.append((x-.35*w*t, y+w*t, .004+max(0, .078*sin(pi*(.05+.9*s))*(1-t*t)+.008*sin(8*t+6*s)*(1-t*t))))
        loops.append(row+[(a, b, .0004) for a, b, _ in row[::-1]])
    heap = K.loft('cloth', loops, cloth)
    K.paint(heap, aqua, lambda c, k: c.y < .455 and sin(45*c.x+30*c.y) > -.2)
    return out+[heap]


