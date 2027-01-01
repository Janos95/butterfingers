"""The bright IRIS house (DROID, lab id 85a5958f): the round cream dining table with a white pot, its lid, a red spatula and crockery.
Measured in IRIS+85a5958f+2023-07-05-14h-02m-47s and 11h-38m-15s with both room cameras and the wrist's: circles to 1 mm, single points to 2 mm."""
from math import cos, pi, radians, sin, sqrt

import numpy as np

from models import kit as K
from models.room import lamps

FLOOR = -.865                                            # below the arm's base


def _white(name='enamel_white', rgb=(.87, .87, .85)):
    return K.material(name, rgb, .30)


def _steel():
    return K.material('steel_polished', (.62, .61, .59), .20, .9)


def _knob(name, at, size, mat, seed, n=22):
    """A bumpy lump: broccoli, blossom."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(0, 6.3, 4)
    loops = []
    for i in range(1, 10):
        t = pi*i/10
        loops.append([(at[0]+size[0]*sin(t)*cos(a)*(1+.14*sin(4*a+f[0]+5*t)+.08*sin(7*a+f[1])),
                       at[1]+size[1]*sin(t)*sin(a)*(1+.14*sin(4*a+f[0]+5*t)+.08*sin(7*a+f[1])),
                       at[2]-size[2]*cos(t)) for a in 2*pi*np.arange(n)/n])
    return K.loft(name, loops, mat)


@K.model
def white_pot(height=.1115, r=.0978, food=((-.021, .043), (.033, .051), (.050, -.015)), big=1., bare=False):
    """White sauce pan of 19.6 cm, grey inside, with a bed of rice (not if bare) and pieces of broccoli that belong to it. Origin under its foot, the handle along +x."""
    white, grey, steel = _white(), K.material('ceramic_grey', (.30, .30, .33), .45), K.material('handle_grey', (.40, .39, .38), .35, .8)
    w, h, n = .0032, height, 72
    pot = K.revolve('pot', [(0, 0), (.083, 0), (.090, .003), (r-.0025, .010), (r, .020), (r, .050), (r, h-.002),
                            (r-.0008, h), (r-w+.0008, h), (r-w, h-.002), (r-w, .050), (r-w, .022), (r-w-.004, .010),
                            (r-w-.014, .005), (0, .0045)], white, n)
    K.paint(pot, grey, lambda c, m: c.x*m.x+c.y*m.y < -.001 or m.z > .5 and c.z < .02 or c.z > h-.0012)
    z = h-.0135
    for s in (1, -1):
        a = radians(27*s)
        pot = K.join(pot, K.sweep(f'prong_{s}', K.smooth([((r-.0025)*cos(a), (r-.0025)*sin(a), z-.004),
                (r*cos(a)+.012, r*sin(a)*.86, z-.003), (.128, .015*s, z),
                (.146, .0060*s, z+.0015)], 4), K.oval(0, 0, .0050, .0038, .0038, 2.4, 14), steel, up=(0, 1, 0)))
    pot = K.join(pot, K.sweep('handle', [(.138+.0147*i, 0, z+.001+.0162*i/10) for i in range(11)],
                              K.oval(0, 0, .0105, .0055, .0055, 2.6, 18), steel, up=(0, 1, 0)))
    rice, green = K.material('rice', (.74, .68, .50), .9), K.material('broccoli', (.13, .22, .06), .85)
    bed = K.revolve('rice', [(0, .0047), (.074, .0052), (.070, .0085), (.050, .0125), (.020, .0140), (0, .0135)], rice, 40)
    inside = [] if bare else [bed]                                       # own closed parts of the same loose body
    for i, (x, y) in enumerate(food):
        inside.append(_knob(f'broccoli_{i}', (x, y, (.0045 if bare else .0095)+.0145*big), (.021*big, .017*big, .0145*big), green, 5+i))
    pot.name = 'pot'
    return [pot, *inside]


@K.model
def white_cookware_lid(r=.1009):
    """Lid of that pot: a white disc with a ring that goes 5 mm into the pot, and a bow of flat steel along x, 22 mm wide. z = 0 is the disc's lower face."""
    white, steel = _white(), _steel()
    lid = K.revolve('lid', [(0, 0), (.0868, 0), (.0868, -.0050), (.0888, -.0050), (.0888, 0), (r-.0010, 0), (r, .0010),
                            (r, .0035), (r-.0012, .0045), (.060, .0050), (0, .0052)], white, 80)
    top, t, half = .0045, .0040, .0110
    # Height of the strap's middle above the lid, every 5 mm: its edges are what jaws touch.
    s = np.concatenate([[-.0868, -.0860, -.0845], np.arange(-.080, .0801, .005), [.0845, .0860, .0868]])
    z = np.interp(np.abs(s), [0, .007, .014, .021, .028, .035, .0415, .048, .055, .061, .066, .072, .090],
                  [.0350, .0347, .0338, .0322, .0298, .0265, .0226, .0180, .0128, .0085, .0052, .0026, .0018])
    loops = []
    for x, h in zip(s, z):
        d = .0870-abs(x)
        w = half if d > half else sqrt(max(half**2-(half-d)**2, 1e-7))
        b = min(.0008, w/3)
        loops.append([(x, y, top+h+k) for y, k in ((-w+b, -t/2), (w-b, -t/2), (w, -t/2+b), (w, t/2-b), (w-b, t/2), (-w+b, t/2), (-w, t/2-b), (-w, -t/2+b))])
    lid = K.join(lid, K.loft('bow', loops, steel))
    lid = K.join(lid, K.move(K.revolve('vent', [(0, .003), (.0022, .003), (.0022, .0051), (0, .0051)], K.material('vent_dark', (.03, .03, .03), .6), 14),
                             (.003, -.075, 0)))
    lid.name = 'lid'
    return [lid]


@K.model
def cork_mat(r=.0933, height=.008):
    """Round trivet of dark cork."""
    return [K.revolve('mat', [(0, 0), (r-.002, 0), (r, .002), (r, height-.002), (r-.002, height), (0, height)],
                      K.material('cork_dark', (.36, .225, .105), .95), 64)]


@K.model
def white_cookware_bowl(r=.0882, height=.0510, inside=''):
    """White bowl. inside='broccoli' or 'spoon': what lies in it belongs to it; the spoon's handle leans over the rim at 158 degrees."""
    white, more = _white('porcelain', (.90, .90, .90)), []
    prof = [(0, .0030), (.036, .0030), (.038, 0), (.046, 0), (.050, .0030), (.066, .0120), (.079, .0260), (.0855, .0390),
            (r, height-.001), (r-.001, height), (r-.0025, height), (r-.0035, height-.001), (.0815, .0390), (.0750, .0275),
            (.0620, .0150), (.046, .0070), (0, .0060)]
    bowl = K.revolve('bowl', prof, white, 72)
    if inside == 'broccoli':
        green = K.material('broccoli_fresh', (.20, .36, .10), .8)
        for i, (x, y, q) in enumerate(((.010, -.034, .019), (.022, -.016, .017), (-.004, -.020, .015))):
            more.append(_knob(f'floret_{i}', (x, y, .0055+q*.72), (q, q, q*.8), green, 20+i))
    if inside == 'spoon':
        steel = _steel()
        a, b = np.array((-.1105, .0445, .0635)), np.array((.0290, .0010, .0130))
        path = [a+(b-a)*t+np.array((0, 0, -.004*sin(pi*t))) for t in np.linspace(0, 1, 9)]
        spoon = K.sweep('spoon_handle', [tuple(p) for p in path], K.oval(0, 0, .0045, .0016, .0016, 2.4, 12), steel, up=(.3, .95, 0))
        head = K.move(K.move(K.revolve('spoon_head',
                                       [(0, 0), (.012, .0012), (.0185, .0045), (.0200, .0075), (.0185, .0072), (.011, .0034), (0, .0022)],
                                       steel, 30), rot=(0, 9, -17)), (.040, -.0030, .0085))
        bowl = K.join(K.join(bowl, spoon), head)
    bowl.name = 'bowl'
    return [bowl, *more]


@K.model
def blue_paper_cup(r=.0443, foot=.0300, height=.1090):
    """Paper cup, blue with white bands."""
    white, blue = K.material('paper_white', (.88, .88, .86), .6), K.material('paper_blue', (.16, .24, .45), .55)

    def at(z):
        return foot+(r-.0025-foot)*z/height
    zs = [.0, .008, .0085, .0105, .011, .0135, .014, .016, .0165, .045, .072, .081, .0815, .0835, .084, .0865, .087, .089, .0895, .098, height-.003]
    w = .0011
    cup = K.revolve('cup', [(0, .004), (foot-.003, .004), (foot-.002, 0)]+[(at(z), z) for z in zs]+[(r-.0006, height-.0026),
                            (r, height-.0013), (r-.0006, height), (r-.0024, height), (r-.0036, height-.003),
                            (at(.05)-w, .05), (at(.006)-w, .0062), (0, .0062)], white, 48)
    dark = ((.0, .0082), (.0107, .0137), (.0162, .0813), (.0837, .0863), (.0892, .0982))
    K.paint(cup, blue, lambda c, m: c.x*m.x+c.y*m.y > .001 and any(a < c.z < b for a, b in dark))
    return [cup]


@K.model
def clear_tumbler(r=.0350, foot=.0260, height=.055):
    """Small clear cup, drawn pale and solid."""
    w = .0014
    return [K.revolve('tumbler', [(0, .003), (foot-.004, .003), (foot-.003, 0), (foot-.001, 0), (foot, .001), (r, height-.0007), (r-.0007, height), (r-w, height-.0007), (foot-w, .0065), (foot-w-.002, .005), (0, .005)], K.material('tumbler_pale', (.80, .80, .76), .12), 48)]


@K.model
def round_red_spatula(r=.0075, flip=False, thin=None):
    """Spatula, 32 cm: round wooden handle of 15 mm from x = 0, a red silicone blade, its straight edge towards +y (flip: -y).
    thin: half the handle's thickness at its free end, if it tapers from r at the blade."""
    wood, red = K.material('handle_wood', (.72, .55, .37), .6), K.material('silicone_red', (.42, .035, .045), .55)
    along = [0, .0008]+list(np.arange(.005, .2101, .005))+[.217]
    if thin is None:
        handle = K.sweep('handle', [(x, 0, r) for x in along], K.circle(r, 16), wood, up=(0, 0, 1))
    else:                                                # it lies on its lower side, so the thin end is lower
        half = [thin+(r-thin)*x/.217 for x in along]
        handle = K.loft('handle', [[(x, h*cos(a), h+h*sin(a)) for a in 2*pi*np.arange(16)/16] for x, h in zip(along, half)], wood)
    side = -1 if flip else 1
    edge = K.smooth([(.2110, -.0100), (.2240, -.0170), (.2380, -.0280), (.2550, -.0345), (.2780, -.0345), (.3020, -.0265),
                     (.3160, -.0110), (.3215, .0080), (.3225, .0240)], 4)+[(.3205, .0290), (.3150, .0312), (.2950,
                     .0318), (.2700, .0322), (.2480, .0310), (.2330, .0240), (.2220, .0150), (.2110, .0100)]
    pts = [(float(p[0]), side*float(p[1])) for p in edge]
    blade = K.extrude('blade', pts if side > 0 else pts[::-1], r-.0050, r+.0050, red, .0032, 3)
    whole = K.join(handle, blade)
    whole.name = 'spatula'
    return [whole]


@K.model
def white_cookware_table_fork(length=.193, spoon=False):
    """Fork (or spoon) lying on the table: the end of its handle at 0, along x."""
    steel = _steel()
    stem = K.sweep('stem',
                   K.smooth([(0, 0, .0030), (.05, 0, .0040), (.105, 0, .0075), (.135, 0, .0060), (.150, 0, .0040)], 4),
                   K.oval(0, 0, .0048, .0015, .0015, 2.4, 12), steel, up=(0, 1, 0))
    if spoon:
        return [K.join(stem, K.move(K.revolve('head',
                [(0, 0), (.012, .0012), (.0185, .0045), (.0200, .0075), (.0185, .0072), (.011, .0034), (0, .0022)], steel,
                30), (length-.020, 0, .0004)))]
    whole = K.join(stem, K.extrude('palm',
                                   [(.144, -.004), (.156, -.0115), (.166, -.0118), (.166, .0118), (.156, .0115), (.144, .004)],
                                   .0025, .0050, steel, .0008, 1))
    for i in range(4):
        y = -.0118+.00655*i
        whole = K.join(whole, K.box(f'tine_{i}', (.1650, y, .0025), (length, y+.0036, .0048), steel, .0006, 1))
    return [whole]


@K.model
def flower_vase():
    """Tall grey-green vase with cream roses; fixed."""
    clay, stem, rose = K.material('vase_clay', (.60, .60, .55), .75), K.material('stems', (.24, .30, .12), .8), K.material('rose_cream', (.86, .76, .56), .8)
    n = 96
    prof = [(.0580, 0), (.0624, .004), (.0720, .060), (.0800, .140), (.0830, .220), (.0800, .300), (.0680, .370),
            (.0500, .420), (.0440, .441), (.0400, .441), (.0400, .425)]
    vase = K.loft('vase', [[((q+(.0012 if (k//2) % 2 and .003 < z < .43 else 0))*cos(2*pi*k/n),
                             (q+(.0012 if (k//2) % 2 and .003 < z < .43 else 0))*sin(2*pi*k/n),
                             z) for k in range(n)] for q, z in prof], clay)
    parts, rng = [vase], np.random.default_rng(4)
    for i in range(11):
        a, d = 2*pi*i/11*1.6+.3, .030+.055*(i % 3)/2
        tip = (d*cos(a), d*sin(a), .545+.045*((i*7) % 5)/4)
        base = (.022*cos(a), .022*sin(a), .4255)
        parts.append(K.sweep(f'stem_{i}', [base, tip], K.circle(.0028, 7), stem, up=(1, .3, 0)))
        parts.append(_knob(f'rose_{i}', (tip[0], tip[1], tip[2]+.012), (.030+.004*rng.uniform(), .029, .024), rose, 40+i, 16))
    return parts


@K.model
def round_cream_table(r=.5690, floor=FLOOR+.1145):
    """Round cream table on a tulip foot. z = 0 is its top."""
    cream, foot = K.material('laminate_cream', (.84, .81, .72), .38), K.material('foot_cream', (.80, .78, .71), .4)
    return [K.revolve('table_top', [(0, -.024), (r-.045, -.024), (r-.010, -.010), (r, -.0045), (r, -.0015), (r-.0015, 0), (0, 0)], cream, 128),
            K.revolve('table_foot', [(0, floor+.0003), (.300, floor+.0003), (.300, floor+.008), (.200, floor+.022),
                                     (.070, floor+.070), (.045, floor+.200), (.045, -.260), (.070, -.120), (.160, -.0245),
                                     (0, -.0245)], foot, 64)]


def _chair(tag, at, yaw):
    """Chair on bent steel tubes, seat and back of cane in a pale wooden frame; its back towards -x."""
    wood, cane = K.material('chair_beech', (.66, .47, .27), .5), K.material('cane', (.78, .66, .46), .85)
    tube = K.material('chair_tube', (.62, .62, .62), .2, .9)
    parts = [K.box(f'{tag}_seat', (-.21, -.22, .440), (.21, .22, .462), wood, .008, 2), K.box(f'{tag}_cane', (-.17, -.18, .4622), (.17, .18, .4650), cane),
             K.box(f'{tag}_back', (-.268, -.23, .620), (-.246, .23, .850), wood, .010, 3),
             K.box(f'{tag}_back_cane', (-.2458, -.195, .652), (-.2430, .195, .818), cane),
             K.box(f'{tag}_back_cane2', (-.2710, -.195, .652), (-.2682, .195, .818), cane)]
    for s in (-1, 1):
        parts.append(K.sweep(f'{tag}_tube_{s}', K.smooth([(-.257, .19*s, .6195), (-.250, .20*s, .50), (-.215, .235*s, .425),
                (.13, .235*s, .420), (.215, .235*s, .36), (.225, .235*s, .06), (.17, .235*s, .014),
                (-.25, .235*s, .013)], 5), K.circle(.0115, 12), tube, up=(0, 1, 0)))
    parts.append(K.box(f'{tag}_rung', (-.258, -.223, .004), (-.236, .223, .024), tube, .006, 2))
    return [K.move(p, (*at, FLOOR+.0003), (0, 0, yaw)) for p in parts]


@K.model
def round_dining_room(h=1.55):
    """The room round that table: blinds full of daylight at the left (+y), a wall with a pegboard straight ahead (+x), the kitchen at the right (-y). Origin at the arm's base; turn it by 21 degrees."""
    wall, white = K.material('dining_wall', (.68, .69, .71), .9), K.material('kitchen_white2', (.80, .81, .84), .45)
    floor = K.material('floor_grey', (.36, .34, .31), .55)
    stone, steel = K.material('counter_white', (.84, .84, .85), .25), K.material('pull_steel', (.55, .54, .52), .3, .85)
    dark, wood = K.material('dining_dark', (.05, .05, .055), .4), K.material('stool_wood', (.62, .44, .26), .5)
    X0, X1, Y0, Y1 = -2.9, 2.64, -5.6, 1.55
    parts = [K.box('floor', (X0-.1, Y0-.1, FLOOR-.08), (X1+.1, Y1+.1, FLOOR), floor), K.box('ceiling', (X0-.1, Y0-.1, h), (X1+.1, Y1+.1, h+.08), wall),
             K.box('wall_ahead', (X1, Y0, FLOOR+.0002), (X1+.1, Y1, h-.0002), wall),
             K.box('wall_back', (X0-.1, Y0, FLOOR+.0002), (X0, Y1, h-.0002), wall),
             K.box('wall_kitchen', (X0-.1, Y0-.1, FLOOR+.0002), (X1+.1, Y0-.0002, h-.0002), wall),
             K.box('wall_window', (X0-.1, Y1+.0002, FLOOR+.0002), (X1+.1, Y1+.1, h-.0002), wall),
             K.box('skirting', (X1-.012, -1.70, FLOOR+.0003), (X1-.0002, Y1-.12, FLOOR+.10), white, .002, 1)]
    # Blinds: upright slats, each a little turned, bright with the day behind them.
    for i in range(26):
        x = -.75+.127*i
        parts.append(K.move(K.move(K.box(f'slat_{i}', (-.060, -.0012, FLOOR+.03), (.060, .0012, h-.05),
                K.material(f'slat_{i % 2}', ((.80, .92, .97), (.66, .82, .90))[i % 2], .8, emit=(.85, .60)[i % 2])), rot=(0,
                0, 20)), (x, Y1-.045, 0)))
    # Pegboard with a shelf, a plant before it, books in the corner.
    board, hole = K.material('pegboard', (.55, .53, .44), .8), K.material('peg_hole', (.12, .11, .09), .9)
    parts.append(K.box('pegboard', (X1-.030, -1.17, -.40), (X1-.0002, .47, h-.10), board, .003, 1))
    parts += [K.box(f'peg_{i}_{j}', (X1-.0312, -1.06+.155*i, -.24+.155*j), (X1-.0302, -1.045+.155*i, -.225+.155*j),
                    hole) for i in range(10) for j in range(11)]
    parts.append(K.box('board_ledge', (X1-.085, -1.16, -.44), (X1-.0302, -.20, -.4002), K.material('ledge_oak', (.66, .56, .38), .6), .003, 1))
    leaf, pot = K.material('plant_green', (.05, .13, .06), .7), K.material('planter', (.70, .70, .68), .6)
    cx, cy = X1-.42, .22
    parts += [K.move(K.revolve('planter', [(0, 0), (.13, 0), (.16, .30), (.145, .30), (.140, .27), (0, .27)], pot, 32), (cx, cy, FLOOR+.0003))]
    for i in range(16):
        a, z = 2.4*i, -.25+.030*i
        e = (cx+.21*cos(a), cy+.21*sin(a), z+.10)
        parts.append(K.sweep(f'leaf_{i}', K.smooth([(cx+.02*cos(a), cy+.02*sin(a), FLOOR+.272),
                (cx+.05*cos(a), cy+.05*sin(a), z-.06), (cx+.14*cos(a), cy+.14*sin(a), z+.10),
                e], 4), K.oval(0, 0, .014, .0015, .0015, 2., 8), leaf, up=(-sin(a), cos(a), 0)))
    for k in range(7):
        z = FLOOR+.10+.30*k
        parts.append(K.box(f'book_shelf_{k}', (X1-.30, .98, z), (X1-.001, 1.30, z+.012), dark))
        if z < h-.40:
            parts += [K.box(f'book_{k}_{i}', (X1-.24, 1.0+.040*i, z+.0122), (X1-.05, 1.034+.040*i,
                    z+.19+.02*((i*3+k) % 4)), K.material(f'book_{(i+k) % 5}',
                    ((.70, .68, .62), (.55, .10, .12), (.15, .16, .20), (.75, .72, .55), (.35, .40, .42))[(i+k) % 5],
                    .7)) for i in range(7)]
    # Kitchen: cupboards along the wall ahead, the island with its rounded bar, a refrigerator.
    top = .050
    parts += [K.box('units', (2.02, Y0+.001, FLOOR+.09), (X1-.001, -1.94, top-.0302), white, .002, 1),
              K.box('units_top', (1.98, Y0+.001, top-.030), (X1-.001, -1.90, top), stone, .003, 1),
              K.box('units_foot', (2.08, Y0+.001, FLOOR+.0003), (X1-.001, -1.96, FLOOR+.0898), dark),
              K.box('units_high', (2.28, Y0+.001, .62), (X1-.001, -2.45, h-.001), white, .002, 1)]
    for i in range(6):
        y = -2.02-.48*i
        parts += [K.box(f'unit_drawer_{i}', (2.002, y-.46, -.14), (2.0198, y, .012), white, .003, 1),
                  K.box(f'unit_door_{i}', (2.002, y-.46, -.765), (2.0198, y, -.146), white, .003, 1),
                  K.box(f'unit_pull_{i}', (1.975, y-.30, -.068), (2.0018, y-.16, -.056), steel, .003, 1),
                  K.box(f'unit_grip_{i}', (1.975, y-.05, -.36), (2.0018, y-.038, -.20), steel, .003, 1)]
    parts += [K.box('jar_a', (2.10, -2.10, top+.0002), (2.17, -2.03, top+.09), _white()),
              K.box('jar_b', (2.16, -2.32, top+.0002), (2.23, -2.25, top+.10), K.material('jar_yellow', (.78, .55, .15), .5)),
              K.box('mixer', (2.25, -3.0, top+.0002), (2.40, -2.85, top+.34), dark, .02, 3),
              K.box('packet', (2.25, -3.5, top+.0002), (2.42, -3.34, top+.30), K.material('packet_red', (.62, .16, .14), .5), .01, 2)]
    parts += [K.box('island', (.21, -3.05, FLOOR+.0003), (1.13, -2.28, top-.0402), white, .003, 1),
              K.box('island_long', (-.95, -3.05, FLOOR+.0003), (.2098, -2.70, top-.0402), white, .003, 1)]
    ring = [(1.17, -3.30), (1.17, -1.72), (.25, -1.60), (-.35, -1.68), (-.80, -2.00), (-1.10, -2.55), (-1.15, -3.30)]
    parts += [K.extrude('island_top', ring[::-1], top-.040, top, stone, .004, 2),
              K.sweep('faucet',
                      K.smooth([(.45, -2.95, top+.0002), (.45, -2.95, top+.26), (.45, -2.88, top+.36), (.45, -2.76, top+.36), (.45, -2.72, top+.25)], 6),
                      K.circle(.014, 14), steel, up=(1, 0, 0)), K.box('tissues', (.12, -2.36, top+.0002),
                      (.25, -2.24, top+.12), K.material('tissue_blue', (.10, .13, .32), .6), .004, 2),
              K.box('bottles', (-.35, -2.9, top+.0002), (-.18, -2.75, top+.30), K.material('bottle_dark', (.04, .06, .04), .2), .03, 4)]
    parts += [K.box('fridge', (-2.75, -4.9, FLOOR+.0003), (-1.9, -4.1, .95), K.material('fridge_dark', (.20, .20, .21), .35, .7), .01, 2)]
    seat = K.box('stool_seat', (-.22, -.20, .640), (.22, .20, .672), wood, .012, 3)
    stool = [seat]+[K.sweep(f'stool_leg_{i}', [(x*1.28, y*1.28, .002), (x, y, .6398)], K.circle(.017, 10), wood,
                            up=(1, 0, 0)) for i, (x, y) in enumerate(((-.15, -.14), (.15, -.14), (-.15, .14), (.15, .14)))]
    parts += [K.move(p, (-.70, -1.92, FLOOR+.0045), (0, 0, 25)) for p in stool]
    rug = K.revolve('rug', [(0, 0), (.86, 0), (.86, .004), (0, .004)], K.material('rug_cream', (.66, .63, .57), .95), 72)
    parts.append(K.move(rug, (-.93, -2.02, FLOOR+.0002)))
    parts.append(K.move(K.revolve('rug_ring', [(.78, 0), (.815, 0), (.815, .0008), (.78, .0008)], K.material('rug_grey', (.22, .21, .22), .95), 72),
                        (-.93, -2.02, FLOOR+.0044)))
    parts += _chair('chair_a', (1.02, .62), -100)+_chair('chair_b', (1.52, -.12), 194)+_chair('chair_c', (1.12, -1.02), 116)
    return parts+lamps([(.75, -.25), (.5, -2.6)], h)
