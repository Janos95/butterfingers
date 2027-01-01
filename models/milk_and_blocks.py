"""DROID's RAIL lab, a white and a yellow toy kitchen and what stands on and before them."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K
from models.toy_kitchen import white_toy_kitchen


@K.model
def milk_white_kitchen(stop=72.):
    """The toy kitchen of white_toy_kitchen, of which only the tall door moves (joint `upper`), with this lab's longer counter (605 mm), its tap with two bottle-shaped handles, two star-shaped pot
    stands and the pole of a shelf that is gone. Same origin and axes. The door opens as far as `stop` degrees: there it strikes the edge of the arm's table in the recording (a hinged thing does not
    touch what stands fixed, so the hinge has to end there)."""
    parts, joints = white_toy_kitchen(moving=('upper',))
    joints['upper']['limits'] = [0., radians(stop)]
    parts = [p for p in parts if not p.name.split('.')[0].startswith(('counter', 'tap', 'burner', 'rib'))]
    white, grey = K.material('toy_white', (.80, .82, .84), .42), K.material('toy_grey', (.47, .50, .53), .45)
    black = K.material('milk_felt', (.03, .03, .032), .9)
    ring = [(-.0030, -.0002), (-.0030, -.520), (.012, -.560), (.055, -.588), (.147, -.603), (.239, -.588), (.282, -.560), (.297, -.520), (.297, -.0002)]
    counter = K.extrude('counter', ring[::-1], .4590, .4710, white, .003, 2)
    K.cut(counter, K.move(K.revolve('sink_hole', [(0, .44), (.0690, .44), (.0690, .49), (0, .49)], grey, 56), (.0980, -.1350, 0)))
    parts.append(counter)
    z = .4712
    foot = K.move(K.extrude('tap_foot', K.rounded_rect((-.022, -.082), (.022, .082), .021, 6), z, z+.012, grey, .003, 2), (.240, -.130, 0))
    neck = K.smooth([(.240, z+.0122), (.240, z+.085), (.232, z+.125), (.205, z+.146), (.178, z+.130), (.170, z+.092)], 5)
    parts += [foot, K.sweep('tap', [(x, -.130, y) for x, y in neck], K.circle(.0105, 16), grey, (0, 1, 0))]
    for i, y in enumerate((-.070, -.190)):
        parts.append(K.move(K.revolve(f'tap_{i}', [(0, z+.0122), (.0110, z+.0122), (.0125, z+.022), (.0100, z+.034),
                (.0055, z+.044), (.0065, z+.054), (.0045, z+.060), (0, z+.061)], grey, 24), (.240, y, 0)))
    for i, y in enumerate((-.3205, -.4890)):
        star = K.revolve(f'burner_{i}', [(.0540, z), (.0640, z), (.0640, z+.009), (.0620, z+.012), (.0560, z+.012), (.0540, z+.009), (.0540, z)], grey, 48)
        for k in range(6):
            K.join(star, K.move(K.box('rib', (.026, -.0055, z+.007), (.076, .0055, z+.0200), grey, .002, 1), rot=(0, 0, 60*k+20)))
        parts.append(K.move(star, (.117, y, 0)))
    parts.append(K.move(K.revolve('pole_foot', [(0, 0), (.0190, 0), (.0190, .010), (.0120, .014), (.0120, .370), (0, .372)], grey, 28), (.258, -.522, z)))
    parts.append(K.box('felt', (.200, .165, .8491), (.262, .238, .8502), black))
    return parts, joints


@K.model
def white_milk(w=.050, h=.082, top=.026):
    """Toy milk carton, white with a blue band and a gabled top, on z = 0."""
    white, blue = K.material('white_milk', (.86, .87, .88), .5), K.material('milk_milk_blue', (.03, .22, .62), .5)
    a = w/2
    loops = [[(x*a, y*a, z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for z in (0, .012, .050, .062,
            h)]+[[(-a, -.0016, h+top), (a, -.0016, h+top), (a, .0016, h+top), (-a, .0016, h+top)]]
    ob = K.loft('milk', loops, white)
    return [K.paint(ob, blue, lambda c, n: abs(n.z) < .5 and (c.z < .012 or .050 < c.z < .062))]


@K.model
def ball(r=.021, rgb=(.90, .42, .02)):
    """Ball (toy orange) on z = 0."""
    return [K.revolve('ball', [(0, 0)]+[(r*sin(t), r-r*cos(t)) for t in np.linspace(.12, pi-.12, 18)]+[(0, 2*r)], K.material('milk_orange', rgb, .5), 32)]


@K.model
def wooden_green_block(r=.0195, height=.036, rgb=(.004, .23, .13)):
    """Wooden toy block, an eight-sided post, on z = 0."""
    return [K.revolve('block',
                      [(0, 0), (r-.001, 0), (r, .001), (r, height/2), (r, height-.001), (r-.001, height), (0, height)],
                      K.material('milk_green', rgb, .5), 8)]


def _natural():
    return K.material('milk_natural', (.87, .74, .53), .55)


@K.model
def egg_cup():
    """Turned wooden egg cup, 48 mm wide and 56.5 mm high, on z = 0."""
    line = [(0, 0), (.0195, 0), (.0207, .0012), (.0207, .0040), (.0190, .0062), (.0125, .0095), (.0092, .0140),
            (.0092, .0180), (.0125, .0212), (.0180, .0265), (.0225, .0335), (.0243, .0410), (.0240, .0500),
            (.0233, .0560), (.0227, .0565), (.0215, .0562), (.0217, .0500), (.0216, .0410), (.0190, .0345), (.0150, .0280), (.0090, .0245), (0, .0235)]
    return [K.revolve('cup', line, K.material('milk_cup_wood', (.80, .655, .52), .55), 64)]


@K.model
def arch_block(size=(.0614, .0272, .0275), r=.0140, rise=.0125):
    """Wooden toy block with a low arch cut through it along y, its middle at the origin, on z = 0."""
    a, b, h = size[0]/2, size[1]/2, size[2]
    ring = [(-a, 0)]+[(-r*cos(t), rise*sin(t)) for t in np.linspace(0, pi, 15)]+[(a, 0), (a, h), (-a, h)]
    return [K.extrude('block', ring, -b, b, _natural(), .0006, 2, 'xzy')]


@K.model
def wooden_post(r=.0142, height=.0915):
    """Wooden toy column on z = 0."""
    return [K.revolve('post', [(0, 0), (r-.0008, 0), (r, .0008), (r, height/2), (r, height-.0008), (r-.0008, height), (0, height)], _natural(), 40)]


@K.model
def ball_on_ring(r=.0195, ring=.0165, height=.0495):
    """Wooden toy ball that sits in a short round block, one piece, on z = 0."""
    b, z = r-.0004, height-r
    line = [(0, 0), (r-.0006, 0), (r, .0006), (r, ring-.0004), (r-.0004, ring)]
    s = -((b*b-(b-.0022)**2)**.5)
    line += [(b*cos(t), z+b*sin(t)) for t in np.linspace(np.arcsin(max(-1, (ring-z)/b))+.02, pi/2-.10, 16)]+[(0, height)]
    return [K.revolve('ball', line, _natural(), 40)]


@K.model
def easel(width=.72, low=(.300, -.170), high=(.640, .246), ground=-.76, foot=.27):
    """What stands behind the walnut desk: a pale board that leans back, with a black edge, between two black posts. x runs away from the arm, y from the middle, z = 0 is the desk's top.
    low, high: x and z of the board's lower and upper edge."""
    from models.rail import _pale_wood
    pale, black = K.material('toybox_wood', rough=.5, image=_pale_wood(K.TEX/'toybox_wood.jpg')), K.material('desk_black', (.025, .025, .028), .45)
    (x0, z0), (x1, z1) = low, high
    long = ((x1-x0)**2+(z1-z0)**2)**.5
    turn = np.degrees(np.arctan2(x1-x0, z1-z0))
    w = width/2
    board = K.box('board', (0, -w+.0002, .0002), (.012, w-.0002, long-.0202), pale, .001, 1)
    K.box_uv(board, .6)
    parts = [K.move(p, (x0, 0, z0), (0, turn, 0)) for p in (board,
                    K.box('edge_top', (-.004, -w, long-.020), (.016, w, long), black, .001, 1),
                    K.box('back', (.0122, -w, 0), (.016, w, long-.0202), black, 0, 1))]
    return parts


def _speckled(path, n=1024):
    """White laminate with small grey and black specks; the picture is .6 m wide."""
    from models import textures as T
    r = np.random.default_rng(55)
    im = np.ones((n, n, 3))*np.array([.90, .90, .90])
    y, x = np.mgrid[:n, :n]
    for _ in range(620):
        a, b, s, g = r.integers(n), r.integers(n), 1.2+3.*r.random()**2, .15+.5*r.random()
        lo, hi, left, right = max(0, a-8), min(n, a+9), max(0, b-8), min(n, b+9)
        hit = (y[lo:hi, left:right]-a)**2+(x[lo:hi, left:right]-b)**2 < s*s
        im[lo:hi, left:right][hit] = g
    return T._save(path, im)


def _grain(path, dark, light, cells, seed, n=1024):
    from models import textures as T
    long, fine = T._noise(n, n, cells, seed), T._noise(n, n, (cells[0]*3, cells[1]*2), seed+1)
    return T._save(path, T._mix(dark, light, np.clip(.6*long+.4*fine, 0, 1)))


def _strips(path, n=1024):
    """Grey-blue wall tiles, long and narrow, in several tones; the picture is .30 m wide and high."""
    from models import textures as T
    r, im = np.random.default_rng(7), np.ones((n, n, 3))*np.array([.70, .72, .72])
    rows = 16
    for i in range(rows):
        cut = np.sort(np.r_[0, r.integers(60, n-60, 3), n])
        for a, b in zip(cut[:-1], cut[1:]):
            tone = np.array([[.47, .50, .53], [.55, .58, .60], [.62, .64, .65], [.51, .53, .53]][r.integers(4)])
            im[i*n//rows+4:(i+1)*n//rows-4, a+4:max(a+5, b-4)] = tone
    return T._save(path, im)


SINK = (.0275, .0190, .2220, .1625, -.0702)                # floor of the sink: x0, y0, x1, y1, z
BURNERS = (-.2740, .0885), (-.0745, .0905), (-.2717, .2524), (-.0751, .2542)      # front left, front right, back left, back right
COIL = .0105                                               # height of the black coils on them


@K.model
def yellow_kitchen(ground=-.60):
    """Toy kitchen of birch wood: at the left a tall tower with a grey fridge, a counter of speckled white laminate with four black coils, four dials, a grey sink with a bent tap and a round right end;
    above it a shelf with a grey microwave and wall tiles. All of one piece. The origin is the front left corner of the sink's rim on the counter's top; x runs to the right, y to the back."""
    birch = K.material('milk_birch', rough=.42, image=_grain(K.TEX/'milk_birch.jpg', [.76, .55, .24], [.90, .70, .36], (50, 4), 61))
    brown = K.material('milk_brown', rough=.55, image=_grain(K.TEX/'milk_brown.jpg', [.17, .125, .105], [.31, .235, .20], (90, 3), 63))
    white = K.material('milk_speckled', rough=.35, image=_speckled(K.TEX/'milk_speckled.jpg'))
    tiles = K.material('milk_tiles', rough=.35, image=_strips(K.TEX/'milk_tiles.jpg'))
    grey, dull = K.material('milk_grey', (.52, .53, .54), .42), K.material('milk_front', (.44, .45, .46), .5)
    black = K.material('milk_black', (.018, .018, .02), .38)
    pale = K.material('milk_pale', (.74, .75, .75), .5)
    X, front, wall = -.352, -.032, .335
    parts = []

    def wood(ob, scale=.6, turn=False):
        K.box_uv(ob, scale)
        if turn:
            for d in ob.data.uv_layers['UVMap'].data:
                d.uv = d.uv[1], d.uv[0]
        parts.append(ob)
        return ob
    # counter
    ring = [(X+.0002, front),
            (.215, front)]+[(.222+.189*sin(t), .163-.199*cos(t)) for t in np.linspace(.08, pi-.45, 26)]+[(.268, wall+.012),
            (.268, wall-.0002), (X+.0002, wall-.0002)]
    counter = K.extrude('counter', ring, -.022, 0, white, .0015, 2)
    x0, y0, x1, y1, deep = SINK
    K.cut(counter, K.extrude('sink_hole', K.rounded_rect((.0062, .0062), (.2360, .1742), .018, 6), -.05, .02, grey))
    wood(counter)
    # sink: a tub with a flat rim that lies on the counter
    outer = [[(*p, z) for p in K.rounded_rect(lo, hi, r, 6)] for lo, hi, r, z in (((x0-.004, y0-.004), (x1+.004, y1+.004), .014, deep-.004),
            ((.0064, .0064), (.2357, .1740), .017, -.0002), ((0, 0), (.2421, .1804), .022, .0002),
            ((.0006, .0006), (.2415, .1798), .0215, .0005), ((.0024, .0024), (.2397, .1780), .0205, .0008))]
    sink = K.loft('sink', outer, grey)
    inner = [[(*p, z) for p in K.rounded_rect(lo, hi, r, 6)] for lo, hi, r, z in (((x0, y0), (x1, y1), .012, deep),
            ((.0136, .0136), (.2285, .1668), .015, -.0060), ((.0124, .0124), (.2297, .1680), .016, -.0024),
            ((.0105, .0105), (.2316, .1699), .017, -.0002), ((.0080, .0080), (.2341, .1724), .019, .0009),
            ((.0070, .0070), (.2351, .1734), .020, .0100))]
    K.cut(sink, K.loft('sink_in', inner, grey))
    parts.append(sink)
    parts.append(K.move(K.revolve('drain',
                                  [(.0125, deep+.0001), (.0145, deep+.0001), (.0145, deep+.0009), (.0125, deep+.0009), (.0125, deep+.0001)],
                                  pale, 40), (.1231, .0905, 0)))
    # burners: a grey dish, on it three rings and a star of black tube, one body
    for i, (x, y) in enumerate(BURNERS):
        dish = K.revolve(f'dish_{i}',
                         [(0, .0001), (.0600, .0001), (.0665, .0010), (.0665, .0030), (.0640, .0048), (.0605, .0048), (.0560, .0018), (0, .0018)],
                         grey, 56)
        parts.append(K.move(dish, (x, y, 0)))
        r, coil = .0032, None
        for q in (.0170, .0290, .0410, .0520):
            tube = K.revolve('ring', [(q+r*cos(t), COIL-r+r*sin(t)) for t in np.linspace(0, 2*pi, 11)], black, 56)
            coil = K.join(coil, tube) if coil else tube
        for a in (90, 210, 330):
            K.join(coil, K.move(K.box('spoke', (.0005, -.0020, .0022), (.0560, .0020, COIL-.0012), black, .0006, 1), rot=(0, 0, a+15)))
        coil.name = f'coil_{i}'
        parts.append(K.move(coil, (x, y, 0)))
    for i, (x, y, a) in enumerate(((-.1736, .0197, -25), (-.1750, .1155, 60), (-.1768, .2110, 20), (-.1767, .3010, 0))):
        dial = K.revolve(f'dial_{i}', [(0, .0001), (.0250, .0001), (.0255, .0030), (.0200, .0062), (.0185, .0055), (0, .0055)], grey, 40)
        K.join(dial, K.move(K.box('grip', (-.0165, -.0035, .0050), (.0165, .0035, .0125), grey, .0015, 2), rot=(0, 0, a)))
        parts.append(K.move(dial, (x, y, 0)))
    # tap
    parts.append(K.box('tap_foot', (.0760, .1980, .0001), (.1620, .2560, .0100), grey, .0015, 2))
    parts.append(K.move(K.revolve('tap_body',
                                  [(0, .0102), (.0165, .0102), (.0165, .0340), (.0150, .0365), (.0150, .0430), (.0115, .0450), (0, .0450)],
                                  grey, 32), (.1200, .2270, 0)))
    bow = [(.1200, .2270, .0452), (.1200, .2270, .1300)]+[(.1610-.0410*cos(t), .2270+.0085*(1-cos(t)),
            .1640+.0410*sin(t)) for t in np.linspace(.1, pi-.1, 14)]+[(.2025, .2440, .1450), (.2025, .2440, .1200)]
    parts.append(K.sweep('tap', bow, K.circle(.0088, 16), grey, (0, 1, 0)))
    parts.append(K.sweep('tap_lever',
                         [(.1368, .2270, .0240), (.1500, .2270, .0240), (.1600, .2230, .0300), (.1720, .2170, .0580)],
                         K.circle(.0055, 12), grey, (0, 1, 0)))
    # wall, tiles, pole
    back = wood(K.box('wall', (X+.0002, wall, -.022), (.2670, wall+.012, .4188), brown, .0008, 1), .5, True)
    parts.append(K.box('ledge', (X+.0002, wall-.0140, .0002), (.2100, wall-.0002, .0200), dull, .002, 2))
    wood(K.box('tiles', (-.0245, wall-.0030, .1480), (.2660, wall-.0002, .2318), tiles), .30)
    wood(K.box('tiles_up', (-.0245, wall-.0030, .2462), (.2660, wall-.0002, .4188), tiles), .30)
    parts.append(K.move(K.revolve('pole', [(0, .0002), (.0190, .0002), (.0190, .0070), (.0112, .0090), (.0112, .4188), (0, .4188)], grey, 32),
                        (.2352, wall-.0245, 0)))
    # shelves
    bend = lambda x, y, a, b: [(x+a*sin(t), y-b*cos(t)) for t in np.linspace(0, pi/2, 15)]
    wood(K.extrude('shelf_top',
                   [(X+.0002, .1880), *bend(.0950, wall-.010, .1730, wall-.198), (.2680, wall+.012), (X+.0002, wall+.012)],
                   .4190, .4310, birch, .0025, 2))
    wood(K.extrude('shelf_low',
                   [(X+.0002, .1950), *bend(.0800, wall-.0375, .1370, wall-.2325), (.2130, wall-.0370), (.2130, wall-.0032), (X+.0002, wall-.0032)],
                   .2320, .2460, birch, .0025, 2))
    wood(K.box('partition', (-.0365, .2060, .2462), (-.0247, wall-.0002, .4188), birch, .0008, 1), .6, True)
    # microwave: a shut door between the shelves
    parts.append(K.box('microwave', (X+.0010, .1930, .2464), (-.0380, .2055, .4188), dull, .003, 2))
    pane = K.extrude('pane', [(x, z) for x, z in K.rounded_rect((-.2850, .2860), (-.0990, .3760), .014, 6)], .1915, .1929, black, 0, 1, 'xzy')
    parts.append(pane)
    for i in range(10):
        parts.append(K.move(K.revolve(f'key_{i}', [(0, 0), (.0060, 0), (.0060, .0012), (0, .0012)], pale, 20), (-.2700+.0175*i, .1929, .2660), (90, 0, 0)))
    parts.append(K.box('clock', (-.2230, .1915, .3850), (-.1650, .1929, .4050), pale, 0, 1))
    parts.append(K.sweep('mw_handle', [(-.0700, .1928, .3760), (-.0700, .1720, .3700), (-.0700, .1680, .3400),
            (-.0700, .1680, .3040), (-.0700, .1720, .2760), (-.0700, .1928, .2700)], K.circle(.0070, 12), grey, (1, 0, 0)))
    # tower
    left = -.6000
    side = [(front+.002, ground), (wall+.012, ground), (wall+.012, .4400), (wall-.005, .4520), (front+.022, .4520), (front+.002, .4360)]
    for n, x in (('tower_right', X-.0130), ('tower_left', left)):
        ob = K.extrude(n, side, 0, .0130, birch, .002, 2)
        ob.data.transform(__import__('mathutils').Matrix(((0, 0, 1, x), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1))))
        wood(ob, .6)
    a, b_ = left+.0132, X-.0132
    for n, z in (('tower_top', .4150), ('tower_mid', .1650), ('tower_floor', ground+.03)):
        wood(K.box(n, (a, front+.002, z), (b_, wall+.0118, z+.013), birch, .001, 1))
    parts.append(K.box('tower_back', (a, wall, ground+.0432), (b_, wall+.010, .1648), brown, 0, 1))
    for n, z0, z1 in (('fridge', .1782, .4148), ('cooler', ground+.0432, .1648)):
        parts.append(K.box(n, (a, front+.004, z0), (b_, front+.018, z1), dull, .002, 1))
        parts.append(K.sweep(n+'_handle', [(b_-.030, front+.0042, z1-.045), (b_-.030, front-.018, z1-.055),
                (b_-.030, front-.022, z1-.085), (b_-.030, front-.022, z1-.120), (b_-.030, front-.018, z1-.150),
                (b_-.030, front+.0042, z1-.160)], K.circle(.0080, 12), grey, (1, 0, 0)))
    parts.append(K.box('fridge_pane', (a+.030, front+.0026, .2350), (b_-.062, front+.0039, .3850), black, 0, 1))
    parts.append(K.box('hook', (X+.0002, .1350, .2350), (X+.0120, .1850, .3050), grey, .004, 2))
    # cupboards below
    wood(K.box('cabinet', (X+.0002, front+.024, ground+.05), (.2500, wall+.0118, -.0222-.055), brown, .001, 1), .5, True)
    wood(K.box('apron', (X+.0002, front+.012, -.0770), (.2500, front+.0238, -.0222), brown, .001, 1), .5, True)
    for i, x in enumerate((-.250, .120)):
        parts.append(K.sweep(f'pull_{i}', [(x-.075, front+.0118, -.050), (x-.072, front-.016, -.050),
                (x-.050, front-.022, -.050), (x+.050, front-.022, -.050), (x+.072, front-.016, -.050),
                (x+.075, front+.0118, -.050)], K.circle(.0060, 12), grey, (0, 0, 1)))
    for i, x in enumerate((-.120, -.080)):
        parts.append(K.move(K.revolve(f'knob_{i}', [(0, 0), (.0150, 0), (.0135, .0180), (0, .0190)], grey, 28), (x, front+.0118, -.050), (90, 0, 0)))
    return parts


@K.model
def sauce(r=.0178, shoulder=.0800, height=.1045):
    """Red toy sauce bottle with a nozzle, on z = 0; rings of points every 5 mm where the jaws hold it."""
    red = K.material('milk_red', (.80, .035, .020), .38)
    body = [(0, .0002), (.0100, .0002), (.0105, 0), (r-.0026, 0), (r-.0013, .0004), (r-.0004, .0013),
            (r, .0026)]+[(r, z) for z in np.arange(.010, shoulder-.010, .005)]+[(r, shoulder-.0100),
            (r-.0006, shoulder-.0092), (r-.0006, shoulder-.0080), (r, shoulder-.0070), (r, shoulder-.0010)]
    top = [(r-.0015, shoulder), (.0120, shoulder+.0010), (.0070, shoulder+.0030), (.0046, shoulder+.0070),
           (.0028, height-.0010), (.0018, height), (0, height)]
    return [K.revolve('bottle', body+top, red, 40)]


@K.model
def milk_blue_cup(foot=.0185, rim=.0234, height=.0650, wall=.0013):
    """Light blue plastic toy cup, a little wider at the top, on z = 0."""
    blue = K.material('milk_blue', (.20, .42, .78), .4)
    return [K.revolve('cup', [(0, .0006), (foot-.0030, .0006), (foot-.0025, 0), (foot-.0008, 0), (foot, .0010), (rim, height-.0006), (rim-.0006, height), (rim-wall, height-.0006), (foot-wall, .0025), (0, .0025)], blue, 48)]


def _leopard(path, n=512):
    """Sandy plush with dark rosettes; the picture is .08 m wide."""
    from models import textures as T
    r, y, x = np.random.default_rng(9), *np.mgrid[:n, :n]
    im = T._mix([.70, .50, .24], [.80, .60, .32], T._noise(n, n, (24, 24), 91))
    for i in range(7):
        for j in range(7):
            a, b = (np.array([i+.5*(j % 2), j])+.5+r.uniform(-.16, .16, 2))*n/7
            q = np.degrees(np.arctan2((y-a+n/2) % n-n/2, (x-b+n/2) % n-n/2))
            d = np.hypot((y-a+n/2) % n-n/2, (x-b+n/2) % n-n/2)*(1+.16*np.sin(np.radians(2*q)+r.uniform(0, 6)))
            gap = np.cos(np.radians(q-r.uniform(0, 360))) > .93
            im[(d < 17)] = [.50, .33, .16]
            im[(d > 15) & (d < 25) & ~gap] = [.13, .08, .05]
    return T._save(path, im)


@K.model
def milk_cream_pot(r=.0622, foot=.0512, height=.0620, wall=.0027):
    """Toy cooking pot of cream-coloured plastic with a teal band under its rim and two flat teal handles along x; on z = 0. Rings of points every 5 mm under the rim, where the jaws hold it."""
    cream, teal = K.material('milk_cream', (.88, .82, .66), .35), K.material('milk_teal', (.03, .32, .36), .45)
    h, q = height, foot+.0035
    slope = lambda z: q+(r-.0010-q)*(z-.012)/(h-.012)
    outside = [(0, 0), (foot-.0080, 0), (foot-.0020, .0012), (foot+.0014, .0045), (q, .0120),
               (slope(.028), .028)]+[(slope(z), z) for z in np.arange(h-.0300, h-.0050, .0050)]+[(r-.0006, h-.0030),
               (r, h-.0018), (r-.0005, h-.0004), (r-.0014, h)]
    inside = [(r-wall, h-.0008)]+[(slope(z)-wall-.0008, z) for z in np.arange(h-.0050, h-.0300, -.0050)]+[(slope(.028)-wall-.0008, .028),
            (q-wall-.0010, .0130), (foot-.0040, .0060), (foot-.0110, .0036), (0, .0036)]
    pot = K.revolve('pot', outside+inside, cream, 72)
    lo, hi = h-.0215, h-.0085
    K.join(pot, K.revolve('band', [(r-.0045, lo), (r+.0002, lo), (r+.0004, lo+.0010), (r+.0004, hi-.0010), (r+.0002, hi),
                                   (r-.0045, hi)]+[(r-.0045, z) for z in (hi-.004, lo+.004)], teal, 72))
    for a in (0, 180):
        ear = K.extrude('ear', [(r-.0025, -.0190), (r+.0050, -.0180), (r+.0163, -.0140), (r+.0175, -.0125),
                                (r+.0175, .0125), (r+.0163, .0140), (r+.0050, .0180),
                                (r-.0025, .0190)], lo+.0005, hi-.0005, teal, .0015, 2)
        K.join(pot, K.move(ear, rot=(0, 0, a)))
    return [pot]


@K.model
def leopard(length=.066, r=.0185):
    """Small plush toy with a leopard's spots, two lumps with a waist between them, lying along x on z = 0."""
    fur = K.material('leopard', rough=.95, image=_leopard(K.TEX/'leopard.jpg'))
    line = [(0, 0), (.45*r, .0010), (.80*r, .0050), (r, .0140), (.96*r, .0215), (.74*r, .0290), (.66*r, .0335),
            (.72*r, .0390), (.92*r, .0460), (.96*r, .0530), (.80*r, .0605), (.45*r, .0648), (0, .0660)]
    toy = K.revolve('leopard', [(a, z*length/.066) for a, z in line], fur, 28)
    toy.data.transform(__import__('mathutils').Matrix(((0, 0, 1, -length/2), (0, 1, 0, 0), (-.72, 0, 0, .72*r), (0, 0, 0, 1))))
    K.box_uv(toy, .08)
    return [toy]


def _lump(name, at, size, mat, turn=(0, 0, 0)):
    """An egg-shaped lump."""
    ob = K.revolve(name, [(sin(t), -cos(t)) for t in np.linspace(0, pi, 11)], mat, 18)
    ob.data.transform(__import__('mathutils').Matrix.Diagonal((*size, 1)))
    return K.move(ob, at, turn)


@K.model
def milk_orange_bowl(r=.0824, foot=.0560, height=.0400, wall=.0024):
    """Wide orange plastic bowl on z = 0, in it a plush mouse with a brown belly, thin grey-blue limbs and pink ears."""
    orange, blue = K.material('milk_orange', (1., .37, .0), .4), K.material('milk_mouse', (.42, .52, .58), .9)
    brown, pink = K.material('milk_belly', (.45, .20, .05), .9), K.material('milk_ear', (.72, .33, .36), .9)
    wide = lambda z: foot+.0080+(r-foot-.0085)*((z-.008)/(height-.008))**.8
    rise = np.linspace(.008, height-.0010, 7)
    bowl = K.revolve('bowl', [(0, 0), (foot-.0040, 0), (foot, .0012)]+[(wide(z), z) for z in rise]+[(r-.0006, height),
                              (r-wall, height-.0004)]+[(wide(z)-wall, z) for z in rise[-2:0:-1]]+[(foot+.0010, .0052),
                              (foot-.0070, .0028), (0, .0028)], orange, 64)
    z = .0029
    parts = [bowl, _lump('belly', (.010, -.010, z+.0155), (.0190, .0170, .0154), brown),
             _lump('body', (.026, .013, z+.0125), (.0280, .0105, .0124), blue, (0, 0, 160))]
    for i, (x, y, a, l) in enumerate(((.018, -.034, 80, .010), (.032, -.012, 30, .009), (.004, .026, 120, .009))):
        parts.append(_lump(f'limb_{i}', (x, y, z+.0072), (l, .0058, .0058), blue, (0, 0, a)))
    parts.append(_lump('ear', (.036, .036, z+.0075), (.0105, .0068, .0056), pink, (0, 0, 60)))
    return parts


@K.model
def red_cube(size=.0305, r=.0012):
    """Red-orange toy cube, its middle over the origin, on z = 0; points every 5 mm on its sides, where the jaws hold it."""
    red, n, out = K.material('milk_cube', (.80, .030, .008), .45), 6, []
    for z, d in [(0, r), (r, 0)]+[(size*i/n, 0) for i in range(1, n)]+[(size-r, 0), (size, r)]:
        a = size/2-d
        out.append([(*p, z) for p in K.subdivide([(-a, -a), (a, -a), (a, a), (-a, a)], size/n)])
    return [K.loft('cube', out, red)]


@K.model
def orange_pan(r=.0453, foot=.0385, height=.0353, wall=.0020, reach=.124):
    """Small orange plastic frying pan with a grey handle along +x that rises a little, on z = 0."""
    orange, grey = K.material('milk_orange', (1., .37, .0), .4), K.material('milk_handle', (.42, .44, .45), .45)
    q = foot+.0035
    slope = lambda z: q+(r-.0006-q)*(z-.007)/(height-.007)
    rise = np.linspace(.007, height-.0012, 6)
    pan = K.revolve('pan', [(0, 0), (foot-.0030, 0), (foot, .0010)]+[(slope(z), z) for z in rise]+[(r-.0006, height), (r-wall, height-.0003)]+[(slope(z)-wall, z) for z in rise[-2:0:-1]]+[(q-wall-.0006, .0060), (foot-.0040, .0024), (0, .0024)], orange, 56)
    K.join(pan, K.box('lug', (r-.0022, -.0090, height-.0150), (r+.0110, .0090, height-.0010), orange, .003, 2))
    line = [(r+.0060, 0, height-.0075), (r+.0180, 0, height-.0060), (r+.0400, 0, height-.0010), (reach-.0120, 0, height+.0060), (reach-.0030, 0, height+.0078)]
    K.join(pan, K.sweep('handle', line, K.rounded_rect((-.0080, -.0030), (.0080, .0030), .0028, 4), grey, (0, 1, 0)))
    return [pan]


@K.model
def grey_mouse():
    """Grey plush mouse with pink ears lying along x, its head towards +x, on z = 0."""
    grey, pink = K.material('milk_plush', (.17, .18, .20), .95), K.material('milk_ear', (.72, .33, .36), .9)
    return [_lump('body', (-.0110, 0, .0112), (.0225, .0165, .0111), grey), _lump('head', (.0160, 0, .0098), (.0150, .0115, .0097), grey),
            _lump('ear_0', (.0210, .0150, .0060), (.0070, .0085, .0040), pink), _lump('ear_1', (.0210, -.0150, .0060), (.0070, .0085, .0040), pink)]


@K.model
def grey_drum(r=.0221, height=.0610):
    """Dark grey round block on z = 0."""
    return [K.revolve('drum', [(0, 0), (r-.0010, 0), (r, .0010), (r, height-.0010), (r-.0010, height), (0, height)],
                      K.material('milk_drum', (.12, .125, .14), .6), 48)]


@K.model
def yellow_spool(r=.0155, height=.0470):
    """Yellow round toy block with a waist, on z = 0."""
    side = [(r-.0022*sin(pi*t)**2, .0015+t*(height-.0030)) for t in np.linspace(0, 1, 11)]
    return [K.revolve('spool', [(0, 0), (r-.0012, 0)]+side+[(r-.0012, height), (0, height)], K.material('milk_yellow', (.95, .82, .0), .45), 40)]


@K.model
def black_bottle(r=.0130, height=.1160):
    """Black toy bottle with a long neck and a lip, on z = 0."""
    line = [(0, 0), (r-.0012, 0), (r, .0012), (r, .060), (.93*r, .068), (.70*r, .078), (.50*r, .088), (.46*r, height-.0100),
            (.64*r, height-.0070), (.68*r, height-.0040), (.58*r, height), (0, height)]
    return [K.revolve('bottle', line, K.material('milk_black_plastic', (.010, .010, .012), .35), 36)]
