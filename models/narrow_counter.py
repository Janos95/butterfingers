"""Narrow kitchen of DROID's TRI recordings 52ca9b6a of 8 February 2024, 13h-48m to 15h-00m: a white counter under a window, blue-grey fronts, a drawer drawn out below it. The cart stood still all that time.

Origin: the counter's front top corner beside the garden door. x out of the drawers towards the arm, y along the counter towards the sink, z up. Measured from clicks in both room cameras."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.kitchen_robot_stand import _oak_floor, _strips
from engine.materials import hinge

FLOOR, WALL, TOP, THICK = -.893, -.670, 1.45, .031
OUT = .409                                              # how far the second drawer stands open in all recordings


def _quartz(path):
    """White stone with small grey and glassy chips."""
    n = 1024
    a, b = T._noise(n, n, (150, 150), 2), T._noise(n, n, (90, 90), 2)
    rgb = np.ones((n, n, 3))*np.array([.80, .79, .765])*(1-.05*T._noise(n, n, (8, 8), 4)[..., None])
    for m, c in ((np.clip((a-.70)*16, 0, 1), (.42, .40, .38)), (np.clip((b-.74)*16, 0, 1), (.60, .55, .48))):
        rgb = rgb*(1-m[..., None])+np.array(c)*m[..., None]
    return T._save(path, rgb)


def _stuff():
    return dict(front=K.material('narrow_front', (.060, .070, .095), .38),
                side=K.material('narrow_side', (.075, .088, .118), .42),
                stone=K.material('narrow_stone', rough=.25, image=_quartz(K.TEX/'narrow_quartz.jpg')),
                steel=K.material('narrow_steel', (.63, .62, .60), .24, .95),
                white=K.material('narrow_white', (.78, .78, .77), .45),
                black=K.material('narrow_black', (.018, .018, .020), .30),
                wall=K.material('narrow_wall', (.70, .70, .69), .9),
                day=K.material('narrow_day', (.86, .93, 1.), .5, emit=2.6),
                fold=K.material('narrow_fold', (.80, .87, .95), .6, emit=1.7),
                ply=K.material('narrow_ply', rough=.5, image=_strips(K.TEX/'narrow_ply.jpg', [.88, .70, .45], [.80, .60, .35], 3, 1, 15, .8)))


def _bar(name, y0, y1, z, mat, x=.012, face=-.018, r=.0055):
    """Bar handle along y whose middle lies at x, on two posts from the face."""
    b = K.move(K.extrude(name, K.circle(r, 16), y0, y1, mat, .0008, 1), (x, 0, z), (-90, 0, 0))
    return [b, *(K.move(K.extrude(f'{name}_post_{i}', K.circle(.0045, 12), face+.0002, x-r+.0004, mat), (0, y, z),
                        (0, 90, 0)) for i, y in enumerate((y0+.020, y1-.020)))]


def _spoon(name, tip, neck, z, bowl, mat, r=.021, half=(.0075, .0012)):
    """Flat handle from tip to neck, then a round bowl of radius r round `bowl`, all lying on z."""
    a, b, c = np.array(tip), np.array(neck), np.array(bowl)
    u = (c-b)/np.linalg.norm(c-b)
    e = c-u*(r-.002)
    s = [(-half[1], -half[0]), (half[1], -half[0]), (half[1], half[0]), (-half[1], half[0])]
    h = K.sweep(name+'_handle', K.smooth([(*a, z+.0040), (*(a+(b-a)*.5), z+.0065), (*b, z+.0095), (*e, z+.0125)], 5), s, mat, (0, 0, 1))
    n = 28
    out = K.revolve(name, [(0, .0004), (.45*r, .0014), (.80*r, .0062), (r, .0130), (r-.0014, .0132), (.78*r, .0076), (.42*r, .0030), (0, .0020)], mat, n)
    return [K.join(K.move(out, (*c, z)), h)]


def _strainer(name, c, r, tip, z, m, up=False, drop=.004):
    """Small sieve with a wire net, its rim round c, a flat handle to tip. up: standing on its rim like a tent."""
    net, steel = K.material('narrow_net', (.42, .41, .38), .5, .6), m['steel']
    c, t = np.array(c), np.array(tip)
    u = (t-c)/np.linalg.norm(t-c)
    if up:
        cone = K.revolve(name,
                         [(r-.001, .001), (.62*r, .040), (.22*r, .068), (0, .074), (0, .0755), (.22*r+.001, .0695), (.62*r+.0012, .041), (r+.0005, .0015)],
                         net, 36)
    else:
        cone = K.revolve(name, [(0, .0004), (.55*r, .004), (.90*r, .013), (r, .022), (r-.0012, .022), (.88*r, .0142), (.53*r, .0053), (0, .0016)], net, 36)
    zz = .0030 if up else .0215
    ring = K.sweep(name+'_rim', [(c[0]+r*cos(a), c[1]+r*sin(a), z+zz) for a in np.linspace(.01, 2*pi-.01, 40)], K.circle(.0022, 8), steel, (0, 0, 1))
    s = [(-.0010, -.0065), (.0010, -.0065), (.0010, .0065), (-.0010, .0065)]
    p, q = c+u*(r+.0002), c+u*(r+.022)
    h = K.sweep(name+'_handle', K.smooth([(*p, z+zz), (*q, z+zz-(0 if up else drop)), (*t, z+(.012 if up else .0045))], 5), s, steel, (0, 0, 1))
    return [K.join(K.join(K.move(cone, (*c, z)), ring), h)]


def _cups(c, z, m, handles=((-115, .062), (62, .078), (-160, .070))):
    """Three steel measuring cups in one another, their handles spread, a red band on the lowest."""
    red = K.material('narrow_red', (.55, .035, .030), .4)
    out = []
    for i, (r, h, base) in enumerate(((.0400, .046, 0.), (.0345, .044, .0060), (.0285, .040, .0120))):
        cup = K.revolve(f'cup_{i}',
                        [(0, 0), (.82*r, 0), (.92*r, .003), (r, h), (r-.0012, h), (.92*r-.0014, .0042), (.80*r, .0014), (0, .0014)],
                        m['steel'], 40)
        a = np.radians(handles[i][0])
        s = [(-.0010, -.0065), (.0010, -.0065), (.0010, .0065), (-.0010, .0065)]
        bar = K.sweep(f'cup_{i}_handle', [((r-.0004)*cos(a), (r-.0004)*sin(a), h-.002),
                ((r+.03)*cos(a), (r+.03)*sin(a), h+.002),
                ((r+handles[i][1])*cos(a), (r+handles[i][1])*sin(a), h+.006)], s, m['steel'], (0, 0, 1))
        out.append(K.move(K.join(cup, bar), (*c, z+base+.0004)))
    out.append(K.move(K.revolve('cup_band', [(.0392, .010), (.0408, .010), (.0424, .036), (.0406, .036)], red, 40), (*c, z+.0004)))
    return out


def _juicers(c, g, z, m):
    """A black ring with a ribbed steel cone in it, and a green reamer (g None: without)."""
    ring = K.revolve('juicer', [(0, 0), (.028, 0), (.033, .006), (.035, .030), (.0325, .030), (.0305, .008), (0, .006)], m['black'], 40)
    a = np.linspace(0, 2*pi, 73)[:-1]
    cone = K.loft('juicer_cone', [[((r+d*cos(12*t))*cos(t), (r+d*cos(12*t))*sin(t), h) for t in a] for r, d, h in ((.020, .0014, .0064),
            (.017, .0016, .014), (.010, .0014, .022), (.0035, .0004, .027))], m['steel'])
    return [K.move(ring, (*c, z+.0002)), K.move(cone, (*c, z+.0002)), *([K.move(_reamer(), (*g, z))] if g else [])]


def _reamer():
    """Of a lemon squeezer, green, lying on its side."""
    a = np.linspace(0, 2*pi, 73)[:-1]
    ream = K.loft('reamer', [[((r+d*cos(9*t))*cos(t), (r+d*cos(9*t))*sin(t), h) for t in a] for r, d, h in ((.0215, .0010, 0),
            (.0215, .0026, .006), (.0195, .0032, .022), (.013, .0026, .036),
            (.004, .0006, .046))], K.material('green_reamer', (.045, .36, .03), .4))
    return K.move(ream, (0, 0, .0256), (0, 84, -35))


@K.model
def green_reamer():
    """The green reamer alone, for a sim in which it may be pushed."""
    return [_reamer()]


def _first(out, m):
    """The top drawer, `out` metres open: a plywood box 256 mm wide and 108 mm deep inside, and what lay in it at 15h-00m."""
    front, steel, ply, black, white = (m[k] for k in ('front', 'steel', 'ply', 'black', 'white'))
    f, z, red, blue = -.018, -.1800, K.material('narrow_red', (.50, .02, .01), .4), K.material('narrow_strap', (.035, .025, .16), .6)
    y0, y1, z0, z1, x0, x1 = .055, .335, -.192, -.072, f-.020-.480, f-.0204
    p = [K.box('first', (f-.020, .0420, -.206), (f, .3480, -.064), front, .0012, 1), *_bar('bar_1', .115, .285, -.080, steel),
         K.slab('f_door', (x0, y0, z0), (x1, y0+.012, z1), ply, .5, .001),
         K.slab('f_washer', (x0, y1-.012, z0), (x1, y1, z1), ply, .5, .001),
         K.slab('f_floor', (x0+.0002, y0+.0122, z0+.004), (x1, y1-.0122, z), ply, .5, 0),
         K.slab('f_back', (x0, y0+.0122, z0+.0042), (x0+.012, y1-.0122, z1), ply, .5, .001, 1),
         K.slab('f_front', (x1-.012, y0+.0122, z+.0002), (x1-.0002, y1-.0122, z1), ply, .5, .001, 1)]
    p = [K.move(q, (out, 0, 0)) for q in p]
    grip = [(.2283, .2450), (.2250, .2309), (.2127, .2225), (.2006, .2219), (.1894, .2149), (.1511, .1281), (.1446, .1241),
            (.1336, .1315), (.1362, .1500), (.1564, .2038), (.1762, .2270), (.1841, .2543)]
    p += [K.extrude('grip', grip, z+.0002, z+.0270, white, .004, 2), K.sweep('strap',
                    K.smooth([(.2150, .2200, z+.013), (.2084, .1777, z+.013), (.1936, .1456, z+.013), (.1650, .1260, z+.013), (.1510, .1262, z+.013)], 6),
                    [(-.0008, -.009), (.0008, -.009), (.0008, .009), (-.0008, .009)], blue, (0, 0, 1)),
          K.move(K.revolve('ball', [(0, 0), (.012, .0005), (.024, .008), (.030, .022), (.028, .036), (.018, .047), (0, .050)], black, 32),
                 (.062, .268, z+.0002))]
    for i, (a, b, c) in enumerate((((.052, .222), (.000, .168), .0085), ((.012, .226), (.002, .300), .0100))):
        u = np.array(b)-np.array(a)
        p += [K.move(K.revolve(f'red_{i}', [(c*sin(t), c-c*cos(t)) for t in np.linspace(0, pi, 11)], red, 20),
                     (*a, z+.0002)), K.sweep(f'handle_{i}', [(*(np.array(a)+u*.14), z+.0095), (*b, z+.0095)],
                     K.rounded_rect((-.0070, -.0022), (.0070, .0022), .001, 2), black if not i else steel, (0, 0, 1))]
    cable = lambda n, q: K.sweep(n, K.smooth([(x, y, z+h) for x, y, h in q], 8), K.circle(.0017, 8), black, (0, 0, 1))
    return p+[cable('wire_0', [(-.02, .100, .0024), (.050, .092, .0024), (.095, .120, .0024), (.1080, .165, .0024),
                               (.100, .205, .0024), (.060, .215, .0024)]), cable('wire_1', [(-.06, .306, .0024),
                               (.010, .314, .0024), (.080, .310, .0024), (.112, .275, .0024),
                               (.128, .232, .0024)]), cable('wire_2', [(-.10, .150, .0024), (-.040, .130, .0024),
                               (.020, .134, .0062), (.064, .150, .0062), (.080, .176, .0062)])]


@K.model
def dishwasher_drawers(slides=False, out=OUT, load='afternoon', first=0., reamer=True):
    """The drawer unit left of the dishwasher: three fronts, 30 cm wide. Its second drawer is a plywood box 25 cm wide and 14 cm deep, `out` metres open; slides=True: on runners, joint `drawer`.
    load: what lies in it at 14h-54m ('afternoon') or at 13h-49m ('noon'); it is part of the drawer; reamer=False: without the green one.
    first: how far the drawer above it stands open; it holds a white grip with a blue strap, a black ball, measuring spoons with red knobs and cables, all fast."""
    m = _stuff()
    front, side, steel, ply = m['front'], m['side'], m['steel'], m['ply']
    f, b = -.018, -.640
    parts = [K.box('panel_door', (b, .018, FLOOR+.0002), (-.018, .040, -THICK-.0004), side, .001, 1), K.box('panel_washer', (b, .347, FLOOR+.0002), (f-.021, .3555, -THICK-.0004), side),
             K.box('back', (b, .0402, FLOOR+.0002), (b+.010, .3468, -THICK-.0004), side), K.box('plinth', (-.075, .0402, FLOOR+.0002), (-.060, .3468, -.812), m['black']),
             *(_first(first, m) if first else [K.box('front_1', (f-.020, .0420, -.206), (f, .3480, -THICK-.004), front, .0012, 1), *_bar('bar_1', .115, .285, -.0715, steel), K.box('box_1', (b+.012, .058, -.180), (f-.0202, .334, -.090), ply)]),
             K.box('front_3', (f-.020, .0420, -.805), (f, .3480, -.565), front, .0012, 1), *_bar('bar_3', .115, .305, -.600, steel), K.box('box_3', (b+.012, .058, -.780), (f-.0202, .334, -.600), ply)]
    y0, y1, z0, z1, x0, x1 = .055, .335, -.324, -.216, f-.020-.480, f-.0204
    d = [K.box('drawer', (f-.020, .0420, -.562), (f, .3480, -.209), front, .0012, 1), *_bar('bar_2', .115, .285, -.246, steel)]
    d += [K.slab('d_door', (x0, y0, z0), (x1, y0+.012, z1), ply, .5, .001), K.slab('d_washer', (x0, y1-.012, z0), (x1, y1, z1), ply, .5, .001), K.slab('d_floor', (x0+.0002, y0+.0122, z0+.009), (x1, y1-.0122, -.303), ply, .5, 0),
          K.slab('d_back', (x0, y0+.0122, z0+.0092), (x0+.012, y1-.0122, z1), ply, .5, .001, 1), K.slab('d_front', (x1-.012, y0+.0122, -.3028), (x1-.0002, y1-.0122, z1), ply, .5, .001, 1)]
    z, s = -.3028, -out
    if load == 'afternoon':
        w = [*_cups((.058, .143), z, m), *_strainer('sieve', (.180, .243), .041, (.297, .188), z, m), *_spoon('spoon', (.352, .2755), (.262, .2795), z, (.2290, .2815), steel, .0195), K.box('spoon_twist', (.112, .2880, z+.0004), (.2060, .2915, z+.0040), steel)]
    elif load == 'noon':
        w = [*_strainer('sieve', (.176, .275), .030, (.2505, .2005), z, m, drop=.0165), *_strainer('sieve_2', (.170, .137), .037, (.3245, .1585), z, m, up=True), *_spoon('spoon', (.100, .3065), (.258, .2975), z, (.2850, .2960), steel, .0170, (.0022, .0016)), *_juicers((.011, .159), (.098, .186) if reamer else None, z, m)]
    else:
        w = []
    d += [K.move(p, (s, 0, 0)) for p in w]
    body = d[0]
    for p in d[1:]:
        body = K.join(body, p)
    body.name = 'drawer'
    if not slides:
        K.move(body, (out, 0, 0))
    return K.cut_up(parts)+[body], (dict(drawer=dict(joint='slide', axis=[1., 0., 0.], limits=[0., .46], q0=out)) if slides else {})


def _shaker(steel):
    return K.revolve('shaker', [(0, 0), (.033, 0), (.036, .004), (.0365, .040), (.031, .100), (.0355, .138), (.0342, .138),
                                (.0296, .100), (.0350, .040), (.034, .006), (0, .0040)], steel, 48)


def _pot(c, m, toward=(-.045, -.215), lid=True):
    """Steel saucepan with a glass lid."""
    steel, glass, blue = m['steel'], K.material('narrow_glass', (.16, .20, .24), .08), K.material('narrow_blue', (.03, .05, .35), .4)
    parts = [K.revolve('pot', [(0, 0), (.082, 0), (.090, .006), (.0935, .020), (.0935, .104), (.0965, .110), (.0965, .112),
                               (.0915, .112), (.0915, .020), (.080, .004), (0, .004)], steel, 64)]
    a, b = np.array(toward)/np.linalg.norm(toward), np.linalg.norm(toward)
    parts.append(K.sweep('pot_handle', K.smooth([(*(a*.0942), .094), (*(a*.125), .100), (*(a*b), .112)], 5),
                         [(-.0025, -.009), (.0025, -.009), (.0025, .009), (-.0025, .009)], steel, (0, 0, 1)))
    if lid:
        parts += [K.revolve('pot_lid',
                            [(0, .134), (.04, .131), (.075, .122), (.0935, .1165), (.0935, .1124), (.075, .1185), (.04, .1275), (0, .1305)],
                            glass, 56), K.sweep('pot_rim',
                            [(.0950*cos(t), .0950*sin(t), .1152) for t in np.linspace(.01, 2*pi-.01, 56)],
                            K.circle(.0019, 8), steel, (0, 0, 1)),
                  K.box('pot_knob', (-.0045, -.010, .1335), (.0045, .010, .172), steel, .003, 2),
                  K.box('pot_label', (-.0060, -.0960, .062), (.0060, -.0937, .072), blue)]
    return [K.move(p, (*c, .0004)) for p in parts]


def _jug(steel):
    prof = [(.036, 0), (.041, .004), (.043, .018), (.037, .070), (.0325, .105), (.0345, .140), (.043, .171)]
    return [K.revolve('jug', [(0, 0), *prof, *((r-.0016, z+.0008) for r, z in prof[:0:-1]), (0, .0055)], steel, 48),
         K.sweep('jug_handle',
                 K.smooth([(-.0390, 0, .150), (-.062, 0, .152), (-.073, 0, .120), (-.062, 0, .060), (-.0410, 0, .045)], 5),
                 [(-.006, -.0015), (.006, -.0015), (.006, .0015), (-.006, .0015)], steel, (0, 1, 0))]


@K.model
def narrow_jug():
    """The steel jug alone, 171 mm high, handle towards -x: for a sim in which it may be pushed."""
    return _jug(_stuff()['steel'])


@K.model
def narrow_things(tent=True, bowl=(-.154, .160), fruit=True, jug=(-.295, .088, 0), pail=(-.515, .275, 14), pot=(-.2165, .713), peeler=True, shaker=None):
    """What stands on the counter: pail with a green lid, steel jug, steel bowl with fruit, saucepan, sieve, peeler. Places (and turns) as at 14h-54m; None: not there."""
    m = _stuff()
    steel, parts = m['steel'], []
    if pail:
        cream, green = K.material('narrow_pail', (.72, .71, .66), .5), K.material('narrow_green', (.10, .30, .10), .45)
        ring = lambda z, d, r=.030: [(x, y, z) for x, y in K.rounded_rect((-.095-d, -.110-d), (.095+d, .110+d), r, 6)]
        p = [K.loft('pail', [ring(0, -.006), ring(.004, 0), ring(.205, .014)], cream), K.loft('pail_lid', [ring(.2052, .022, .036), ring(.222, .023, .036), ring(.238, .010, .036), ring(.246, -.030, .036)], green), K.box('pail_catch', (.1175, -.018, .196), (.124, .018, .214), cream, .003, 2)]
        parts += [K.move(q, (*pail[:2], .0004), (0, 0, pail[2])) for q in p]
    if jug:
        parts += [K.move(p, (*jug[:2], .0004), (0, 0, jug[2]+24)) for p in _jug(steel)]
    if bowl:
        lime, dark = K.material('narrow_lime', (.16, .30, .03), .5), K.material('narrow_avocado', (.045, .040, .025), .6)
        n = len(parts)
        out = [(.040, 0), (.052, .004), (.074, .022), (.090, .046), (.0985, .0755)]
        parts.append(K.revolve('bowl', [(0, 0), *out, (.0965, .0755), *((q-.0018, z+.0012) for q, z in out[3:0:-1]), (0, .0020)], steel, 64))
        parts += [] if not fruit else [K.move(K.revolve(f'fruit_{i}', [(q*sin(t), h*(1-cos(t))) for t in np.linspace(0, pi, 13)], c, 24), (x, y, z), (12, 25, 0)) for i, (x, y, z, q, h, c) in enumerate(((.032, .026, .012, .026, .028, dark), (-.032, .020, .012, .024, .026, lime), (.002, -.034, .012, .024, .025, lime)))]
        for q in parts[n:]:
            K.move(q, (*bowl, .0004))
    if pot:
        parts += _pot(pot, m)
    if shaker:
        parts.append(K.move(_shaker(steel), (*shaker, .0004)))
    if tent:
        parts += _strainer('tent', (-.243, .523), .036, (-.322, .550), .0004, m, up=True)
    if peeler:
        blue = K.material('narrow_blue', (.03, .05, .35), .4)
        parts += [K.sweep('peeler', K.smooth([(-.225, .566, .0115), (-.170, .578, .0115), (-.120, .566, .0115)], 6), K.circle(.0095, 12), blue, (0, 0, 1)), K.move(K.extrude('peeler_head', K.rounded_rect((-.028, -.013), (.028, .013), .006, 4), .0004, .0200, m['white'], .002, 2), (-.0895, .560, 0), (0, 0, -14))]
    return parts


@K.model
def narrow_room(light=5., side=True):
    """Counter with sink and dishwasher, wall with the window and the garden door, the stove side, the far short counter."""
    m = _stuff()
    front, sidec, stone, steel, white, black, wall, day, fold = (m[k] for k in ('front', 'side', 'stone', 'steel', 'white', 'black', 'wall', 'day', 'fold'))
    floor = K.material('narrow_floor', rough=.35, image=_oak_floor(K.TEX/'narrow_floor.jpg'))
    lamp, wood = K.material('narrow_lamp', (1., .95, .86), .5, emit=light), K.material('narrow_shelf', (.55, .38, .20), .5)
    sink = K.material('narrow_sink', (.74, .74, .73), .2)
    F, W, x1, y0, y1 = FLOOR, WALL, 1.75, -1.66, 3.16
    parts = [K.slab('floor', (W-.1, y0-.1, F-.05), (x1+.1, y1+.1, F), floor, 1.1, 0, 1), K.box('ceiling', (W-.1, y0-.1, TOP), (x1+.1, y1+.1, TOP+.05), white),
             K.box('wall_low', (W-.1, .010, F+.0002), (W, y1, .197), wall),
             K.box('wall_a', (W-.1, .010, .1972), (W, .500, TOP-.0002), wall),
             K.box('wall_b', (W-.1, 2.300, .1972), (W, y1, TOP-.0002), wall),
             K.box('wall_up', (W-.1, .5002, 1.05), (W, 2.2998, TOP-.0002), wall),
             K.box('wall_door', (W-.1, y0, F+.0002), (W, -1.020, TOP-.0002), wall), K.box('wall_over', (W-.1, -1.0198, 1.22), (W, .0098, TOP-.0002), wall),
             K.box('wall_far', (W-.1, y1+.0002, F+.0002), (x1+.1, y1+.1, TOP-.0002), wall),
             K.box('wall_stove', (W-.1, y0-.1, F+.0002), (x1+.1, y0-.0002, TOP-.0002), wall),
             K.box('wall_near', (x1+.0002, y0, F+.0002), (x1+.1, y1, TOP-.0002), wall)]
    # Window with folded blinds, its sill; the garden door with its blind.
    parts += [K.box('sill', (W-.095, .480, .1975), (W+.020, 2.320, .222), white, .003, 1),
              K.box('window_out', (W-.095, .5004, .2222), (W-.090, 2.2996, 1.0498), day)]
    parts += [K.box(f'window_bar_{i}', (W-.0898, a, .2222), (W-.030, b, 1.0498),
                    white) for i, (a, b) in enumerate(((.5004, .545), (1.165, 1.205), (2.255, 2.2996)))]
    for j, (a, b) in enumerate(((.5454, 1.1646), (1.2054, 2.2546))):
        parts.append(K.box(f'window_low_{j}', (W-.0898, a, .2222), (W-.050, b, .262), white))
        parts += [K.box(f'fold_{j}{i}', (W-.070+.006*(i % 2), a+.004, .345+.047*i),
                        (W-.052+.006*(i % 2), b-.004, .3915+.047*i), day if i % 2 else fold) for i in range(15)]
    parts += [K.box('jamb_a', (W-.0998, -.075, F+.0004), (W+.016, .0096, 1.2198), white, .003, 1),
              K.box('jamb_b', (W-.0998, -1.0196, F+.0004), (W+.016, -.945, 1.2198), white, .003, 1),
              K.box('leaf_low', (W-.070, -.9448, F+.004), (W-.028, -.0752, F+.22), white, .002, 1),
              K.box('leaf_a', (W-.070, -.165, F+.2202), (W-.028, -.0752, 1.2196), white),
              K.box('leaf_b', (W-.070, -.9448, F+.2202), (W-.028, -.855, 1.2196), white)]
    parts += [K.box(f'pleat_{i}', (W-.050+.007*(i % 2), -.8546, F+.2206+.060*i),
                    (W-.034+.007*(i % 2), -.1654, F+.2800+.060*i), day if i % 2 else fold) for i in range(31)]
    parts += [K.box('lock', (W-.0278, -.142, .030), (W-.022, -.098, .240), black, .002, 1), K.sweep('lever',
                    K.smooth([(W-.0215, -.120, .078), (W+.030, -.120, .078), (W+.040, -.135, .074), (W+.040, -.230, .062)], 5),
                    K.circle(.008, 10), black, (0, .2, 1))]
    # Counter round the sink, the corner, the short end.
    a, b, c, d = .835, 1.530, -.570, -.095
    parts += [K.slab('top_a', (W+.0002, 0, -THICK), (0, a, 0), stone, .5, .002),
              K.slab('top_b', (W+.0002, b, -THICK), (0, y1-.0002, 0), stone, .5, .002),
              K.slab('top_c', (d, a+.0002, -THICK), (0, b-.0002, 0), stone, .5, 0),
              K.slab('top_d', (W+.0002, a+.0002, -THICK), (c, b-.0002, 0), stone, .5, 0),
              K.slab('top_e', (.0002, 2.530, -THICK), (1.10, y1-.0002, 0), stone, .5, .002),
              K.slab('splash', (W+.0002, .012, .0002), (W+.014, y1-.0002, .105), stone, .5, .001),
              K.slab('splash_far', (W+.0142, y1-.014, .0002), (1.10, y1-.0002, .105), stone, .5, .001)]
    parts += [K.box('basin', (c-.012, a-.012, -.240), (d+.012, b+.012, -.228), sink),
              K.box('basin_a', (c-.012, a-.012, -.2278), (d+.012, a-.0002, -THICK-.0004), sink),
              K.box('basin_b', (c-.012, b+.0002, -.2278), (d+.012, b+.012, -THICK-.0004), sink),
              K.box('basin_c', (c-.012, a, -.2278), (c-.0002, b, -THICK-.0004), sink),
              K.box('basin_d', (d+.0002, a, -.2278), (d+.012, b, -THICK-.0004), sink),
              K.box('basin_mid', (c, 1.155, -.2278), (d, 1.175, -.060), sink, .004, 2),
              K.move(K.revolve('drain', [(0, 0), (.040, 0), (.043, .003), (0, .003)], steel, 28), (-.33, 1.01, -.2278))]
    parts += [K.sweep('faucet', K.smooth([(-.622, 1.300, .0002), (-.622, 1.300, .330), (-.600, 1.300, .420),
            (-.540, 1.300, .455), (-.480, 1.300, .420), (-.465, 1.300, .330),
            (-.465, 1.300, .165)], 8), K.circle(.011, 14), steel, (0, 1, 0)), K.move(K.revolve('faucet_foot', [(.012, 0),
            (.026, 0), (.024, .05), (.012, .055)], steel, 28), (-.622, 1.300, .0002)),
              K.sweep('faucet_lever', [(-.610, 1.322, .040), (-.590, 1.385, .060)], K.circle(.005, 8), steel, (0, 0, 1)),
              K.move(K.revolve('disp', [(0, 0), (.020, 0), (.020, .055), (.012, .060), (.012, .078), (0, .078)], steel, 28), (-.595, 1.040, .0002)),
              K.box('disp_spout', (-.5830, 1.034, .066), (-.530, 1.046, .076), steel, .003, 1)]
    clear = K.material('narrow_soap', (.62, .68, .68), .12)
    parts += [K.move(K.revolve('soap',
                               [(0, 0), (.036, 0), (.038, .004), (.038, .105), (.030, .125), (.016, .135), (.016, .150), (0, .150)],
                               clear, 36), (-.575, .872, .0002)), K.move(K.revolve('soap_pump',
                               [(0, 0), (.017, 0), (.017, .016), (.007, .020), (.007, .040), (0, .040)], steel, 24), (-.575,
                               .872, .1504)), K.box('soap_spout', (-.5790, .8765, .1762), (-.571, .920,
                               .1882), steel, .002, 1)]
    # Below it: dishwasher, sink cupboards, the corner; the short end with an open black oven.
    parts += [K.box('washer', (-.600, .3582, F+.10), (-.020, .7848, -.040), front, .0012, 1),
              *_bar('washer_bar', .408, .733, -.0755, steel, .055, -.020, .0065),
              K.box('washer_foot', (-.55, .3582, F+.0002), (-.075, .7848, F+.0998), black)]
    parts += [K.box('body_1', (-.640, .7872, F+.10), (-.0385, 2.545, -.245), sidec),
              K.box('body_1_up', (-.0800, .7872, -.2448), (-.0385, 2.545, -THICK-.0004), sidec),
              K.box('body_1_foot', (-.60, .7872, F+.0002), (-.075, 2.545, F+.0998), black),
              K.box('corner', (-.640, 2.5454, F+.0002), (.018, y1-.0004, -THICK-.0004), sidec)]
    for i, (p, q) in enumerate(((.7880, 1.355), (1.3580, 1.925), (1.9280, 2.520))):
        parts += [K.box(f'low_{i}', (-.038, p, F+.105), (-.018, q, -.185), front, .0012, 1),
                  K.box(f'blind_{i}', (-.038, p, -.182), (-.018, q, -THICK-.005), front, .0012, 1),
                  *_bar(f'low_bar_{i}', p+.21, p+.38, -.219, steel, .020)]
    parts += [K.box('body_2', (.0184, 2.569, F+.10), (1.0998, y1-.0004, -THICK-.0004), sidec),
              K.box('body_2_foot', (.0184, 2.62, F+.0002), (1.0998, y1-.0004, F+.0998), black)]
    for i, (p, q) in enumerate(((.045, .520), (.523, 1.097))):
        parts += [K.box(f'end_{i}_{j}', (p, 2.5490, z0), (q, 2.5688, z1), front, .0012,
                        1) for j, (z0, z1) in enumerate(((-.206, -THICK-.005), (-.470, -.209), (-.788, -.473)))]
        parts += [K.box(f'end_bar_{i}_{j}', (p+.10, 2.518, z-.005), (q-.10, 2.528, z+.005), steel, .002, 1) for j, z in enumerate((-.075, -.250, -.515))]
        parts += [K.box(f'end_post_{i}_{j}{k}', (x, 2.5282, z-.004), (x+.008, 2.5488, z+.004),
                        steel) for j, z in enumerate((-.075, -.250, -.515)) for k, x in enumerate((p+.12, q-.13))]
    # On the far end: dish rack, kettle, a coffee machine; the tall unit with the microwave; cupboards.
    parts += [K.box('rack_tray', (-.42, 1.760, .0002), (-.15, 2.120, .030), black, .004, 2), *(K.sweep(f'rack_{i}', K.smooth([(-.415, 1.775+.03*i, .0305),
            (-.415, 1.775+.03*i, .125), (-.16, 1.775+.03*i, .125),
            (-.16, 1.775+.03*i, .0305)], 3), K.circle(.002, 6), steel, (0, 1, 0)) for i in range(12)),
              *(K.sweep(f'rack_long_{i}', [(x, 1.770, .1275), (x, 2.112, .1275)], K.circle(.0025, 6), steel,
                        (0, 0, 1)) for i, x in enumerate((-.414, -.161)))]
    parts += [K.move(K.revolve('kettle', [(0, 0), (.075, 0), (.078, .010), (.060, .150), (.045, .170), (.012, .176), (.012, .195), (0, .195)], steel, 40),
                     (.12, 2.86, .0002)), K.box('coffee', (-.32, 2.78, .0002), (-.10, 2.98, .30), black, .01,
                     2), K.box('coffee_front', (-.27, 2.774, .20), (-.15, 2.7798, .26), steel, .002, 1),
              K.box('board_maple', (.30, y1-.040, .0002), (.72, y1-.0145, .32), wood, .004, 2)]
    parts += [K.box('tall', (1.1002, 2.560, F+.0002), (1.70, y1-.0004, TOP-.0004), white),
              K.box('oven', (1.12, 2.540, .28), (1.68, 2.5598, .68), black, .004, 1),
              K.box('oven_frame', (1.14, 2.5340, .62), (1.66, 2.5398, .67), steel),
              K.box('oven_low', (1.12, 2.540, -.42), (1.68, 2.5598, .24), black, .004, 1)]
    parts += [K.box('upper_far', (-.20, y1-.345, .50), (1.0998, y1-.0004, TOP-.0004), white, .002, 1),
              *(K.box(f'upper_line_{i}', (x, y1-.3462, .51), (x+.003, y1-.3452, TOP-.02), black) for i, x in enumerate((.22, .66)))]
    parts += [K.box('shelf_1', (W+.0002, 2.40, .470), (-.30, y1-.35, .500), wood, .002, 1),
              K.box('shelf_2', (W+.0002, 2.40, .800), (-.30, y1-.35, .830), wood, .002, 1)]
    # Over the bowl: white cupboard on a wooden shelf, a glass cake stand.
    cake = K.material('narrow_cake', (.075, .16, .055), .12)
    parts += [K.box('shelf', (W+.0002, .075, .527), (-.400, .525, .566), wood, .002, 1),
              K.box('shelf_box', (W+.0002, .076, .5662), (-.4004, .270, TOP-.0004), white, .001, 1),
              K.move(K.revolve('cake', [(0, 0), (.060, 0), (.050, .012), (.016, .026), (.012, .090), (.028, .108),
                                        (.120, .116), (.130, .134), (.122, .134), (.110, .124),
                                        (0, .122)], cake, 48), (-.530, .400, .5664))]
    parts += [K.box('socket', (W+.0144, .440, .040), (W+.020, .512, .100), white, .002, 1)]
    if side:
        # Across: three drawers beside the stove, the counter with the hob, a hood.
        s, e = -1.000, y0+.0004
        parts += [K.slab('side_top', (W+.0002, e, -THICK), (.110, s+.020, 0), stone, .5, .002),
                  K.box('side_body', (W+.0002, e, F+.10), (.108, s-.0204, -THICK-.0004), sidec),
                  K.box('side_foot', (W+.0002, e, F+.0002), (.108, s-.07, F+.0998), black)]
        for i, (z0, z1) in enumerate(((-.206, -THICK-.005), (-.470, -.209), (-.788, -.473))):
            parts += [K.box(f'side_front_{i}', (W+.005, s-.020, z0), (.106, s, z1), front, .0012, 1),
                      K.box(f'side_bar_{i}', (W+.26, s+.022, z1-.045), (W+.52, s+.032, z1-.035), steel, .002, 1),
                      *(K.box(f'side_post_{i}{k}', (x, s+.0002, z1-.044), (x+.008, s+.0218, z1-.036), steel) for k, x in enumerate((W+.29, W+.48)))]
        parts += [K.box('stove', (.1124, e, F+.02), (.872, s-.010, -.012), black, .003, 1),
                  K.box('hob', (.1124, e, -.0118), (.872, s+.010, .006), steel, .003, 1),
                  K.box('oven_door', (.130, s-.0098, -.62), (.855, s+.012, -.150), black, .004, 2),
                  K.box('panel', (.1144, s-.0098, -.146), (.870, s+.020, -.013), steel, .004, 2),
                  K.box('door_bar', (.150, s+.034, -.200), (.835, s+.050, -.184), steel, .004, 2),
                  *(K.box(f'door_post_{i}', (x, s+.0122, -.198), (x+.014, s+.0338, -.186), steel) for i, x in enumerate((.17, .80))),
                  K.box('stove_low', (.130, s-.0098, -.80), (.855, s+.012, -.626), steel, .004, 2)]
        parts += [K.move(K.revolve(f'dial_{i}', [(0, 0), (.021, 0), (.019, .022), (0, .023)], steel, 24),
                         (.22+.13*i, s+.0202, -.078), (-90, 0, 0)) for i in range(5)]
        parts += [K.box(f'grate_{i}', (.15+.18*i, e+.09, .0062), (.31+.18*i, s-.06, .030), black, .003, 1) for i in range(4)]
        parts += [K.box('side_upper', (W+.0002, e, .50), (.108, e+.34, TOP-.0004), white, .002, 1),
                  K.box('hood', (.1124, e, .62), (.872, e+.45, .72), steel, .004, 1),
                  K.box('hood_up', (.33, e, .7202), (.65, e+.26, TOP-.0004), steel, .003, 1),
                  K.box('side_splash', (W+.0002, e, .0302), (1.0, e+.010, .4998), white)]
        parts += [K.slab('side_top_2', (.8744, e, -THICK), (x1-.0004, s+.020, 0), stone, .5, .002),
                  K.box('side_body_2', (.8744, e, F+.0002), (x1-.0004, s, -THICK-.0004), front)]
    parts += [K.box(f'lamp_{i}', (x-.14, y-.14, TOP-.02), (x+.14, y+.14, TOP-.0004), lamp, .01,
                    2) for i, (x, y) in enumerate(((.35, .20), (.35, 1.60), (1.1, -.40)))]
    return K.cut_up(parts)


@K.model
def pestle(crack=True):
    """Wooden pestle, 295 mm long: a head of 39 mm, a neck of 28 mm, a thicker middle, a flared far end. It lies along +x, its axis at z = 0, the head's face at x = 0."""
    wood, end = K.material('narrow_beech', rough=.6, image=_strips(K.TEX/'narrow_beech.jpg', [.80, .70, .54], [.71, .60, .43], 6, 1, 19, .9)), K.material('narrow_endgrain', (.50, .36, .18), .8)
    prof = [(0, .0175), (.002, .0194), (.0205, .0194), (.024, .0180), (.0275, .0157), (.0310, .0142), (.036, .0140), (.060, .0140), (.085, .0147), (.115, .0156), (.15, .0161), (.19, .0160), (.22, .0153), (.243, .0146), (.255, .0147), (.272, .0162), (.285, .0178), (.2925, .0185), (.295, .0172)]
    line = [(0., 0.)]
    for (a, r), (b, s) in zip(prof[:-1], prof[1:]):
        n = max(1, int(np.ceil((b-a)/.0045)))
        line += [(r+(s-r)*k/n, a+(b-a)*k/n) for k in range(n)]
    line += [(prof[-1][1], prof[-1][0]), (0., prof[-1][0])]
    ob = K.revolve('pestle', line, wood, 40)
    K.box_uv(ob, .35)
    K.paint(ob, end, lambda c, n: abs(n.z) > .9)
    return [K.move(ob, (0, 0, 0), (0, 90, 0))]


HINGE, RISE = .2276, .2458                               # the white pail: the lid's pins over the counter, slope of its rim


def _around(half, n=30):
    """A closed outline, mirrored at x = 0, from points of its right half (from the back to the front), with points 4 to 5 mm apart in front."""
    p = K.smooth([(x, y, 0) for x, y in half], 8)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.array(p), axis=0), axis=1))]
    q = np.stack([np.interp(np.linspace(0, d[-1], n*2+1), d, c) for c in np.array(p)[:, :2].T], 1)
    q[0, 0] = q[-1, 0] = 0
    return np.concatenate([q, q[-2:0:-1]*[-1, 1]])


@K.model
def compost(gives=0.):
    """White pail for kitchen waste, 257 x 186 mm at its rim, which slopes by 14 degrees: 247 mm over the counter at the back, 201 in front. Green hoop and green lid on two pins at the back. The front of the lid ends in a tab with a hole for the thumb, which stands off the pail.
    Origin on the counter under the middle of the pins (they run along x); the front towards -y. Measured at the rim, the pins, the knob, the foot and the hole in both room cameras of 15h-36m (rim and foot to 1 pixel). The lid turns by 89 degrees and falls freely when pushed off its rest (video of 15h-38m-23s).
    gives: how far past its rest the lid can be pushed (radians). The real one bends back to its rest when let go, this one stays there."""
    white, green = K.material('compost', (.74, .73, .69), .45), K.material('narrow_compost_lid', (.075, .235, .055), .35)
    dark = K.material('narrow_compost_pin', (.10, .09, .08), .6)
    middle = np.array([0, -.0905])
    fit = lambda q, sx, sy: (q-middle)*[sx, sy]+[0, -.0970]
    rim = fit(_around([(0, .012), (.045, .012), (.078, .004), (.104, -.035), (.121, -.095), (.1235, -.140), (.108, -.170), (.060, -.184), (0, -.190)]),
              1.02, .922)
    foot = fit(_around([(0, -.020), (.045, -.020), (.070, -.028), (.090, -.055), (.101, -.095), (.101, -.118), (.086, -.136), (.045, -.146), (0, -.149)]),
               1.0055, 1.0154)
    ring = lambda q, z: [(x, y, z) for x, y in q]
    slope = lambda q, down: [(x, y, .2235-down+RISE*(y+.0970)) for x, y in q]                  # `down` below the upper edge
    mid = lambda t: foot+(rim-foot)*t
    small = lambda q, d, c=(0, -.0970): q-d*(q-c)/np.linalg.norm(q-c, axis=1)[:, None]
    body = K.loft('pail', [ring(small(foot, .003), 0), ring(foot, .004), slope(small(mid(.88), .006), .0245),
                           slope(small(rim, .001), .023), slope(rim, .0205), slope(rim, .002), slope(small(rim, .0015), 0),
                           slope(small(rim, .0060), 0), slope(small(rim, .0075), .0025),
                           slope(small(mid(.86), .009), .0285), ring(small(foot, .004), .0045)], white)
    parts = [body]
    for s in (-1, 1):
        parts += [K.box(f'lug_{s}', (s*.060-.010, .0035, HINGE-.016), (s*.060+.010, .0125, HINGE+.016), white, .002, 2),
                  K.move(K.revolve(f'pin_{s}', [(0, 0), (.0025, 0), (.0025, .0012), (0, .0012)], dark, 12), (s*.060, .0126, HINGE+.006), (-90, 0, 0)),
                  K.move(K.revolve(f'knob_{s}', [(0, 0), (.011, 0), (.012, .003), (.010, .007), (0, .008)],
                                   K.material('narrow_compost_knob', (.40, .40, .22), .5), 24), (s*.1262, -.093, .1975), (0,
                                   s*90, 0))]
    hoop = K.smooth([(-.1390, -.093, .1975), (-.146, -.071, .158), (-.147, -.016, .088), (-.120, .055, .030),
                     (-.062, .088, .012), (0, .096, .010), (.062, .088, .012), (.120, .055, .030), (.147, -.016, .088),
                     (.146, -.071, .158), (.1390, -.093, .1975)], 6)
    parts.append(K.sweep('hoop', hoop, K.rounded_rect((-.0065, -.0016), (.0065, .0016), .0012, 2), green, (0, .75, .66)))
    # The lid, in the plane of the rim's upper edge (z = 0), from the pins: a shell of 3 mm, skirt, step, dome. The tab's bump, where the hand lifts, comes out of the skirt.
    top = (_around([(0, .006), (.030, .008), (.052, .006), (.080, .004), (.110, -.034), (.1275, -.095), (.1300, -.140),
                    (.114, -.172), (.062, -.187), (0, -.193)], 60)-middle)*[1.01, .977]+[0, -.0953]
    for _ in range(2):                                   # points every 2 mm along the tab, where jaw and palm push
        top = np.concatenate([[p, (p+q)/2] if min(p[1], q[1]) < -.185 and abs(p[0]+q[0]) < .080 else [p] for p, q in zip(top, np.roll(top, -1, 0))])
    x, y = top.T
    c = np.array([0, -.0953])
    front = np.clip((-.157-y)/.030, 0, 1)
    tab = np.exp(-(x/.030)**4)*front
    out = (top-c)/np.linalg.norm(top-c, axis=1)[:, None]
    def skirt(t, off=0.):                                # t: 0 at the step, 1 at the lower edge; a broad, flat slope in front (41 mm at the tab, then a lip bent down), steep elsewhere
        q = top+out*(.004*t+(.031*front+.008*tab)*min(t, .86)-off*(1-.55*front))[:, None]
        return [(a, b, d) for (a, b), d in zip(q, .0030-(.016+.0005*front+.0040*tab)*t-.006*tab*max(0, t-.86)/.14-off*.9*front)]
    dome = lambda f, z, off=0.: [(a, b, z) for a, b in [0, -.104]+(small(top, off, c)-[0, -.104])*f]
    rise = [(1-.0045/.093*k, .0065+.024*(1-(1-.0045/.093*k)**2)**.75) for k in range(1, 20)]
    T = .0030
    fall = 1, .93, .86, .6, .4, .2, 0
    outer = [skirt(t) for t in fall]+[dome(1-.02, .0065)]+[dome(f, z) for f, z in rise]
    inner = [skirt(t, T) for t in fall]+[dome(1-.02, .0065-T, T)]+[dome(f, z-T, T*f) for f, z in rise]
    lid = K.loft('lid', inner[::-1]+outer, green)
    hole = K.extrude('hole', [(a, b) for a, b in ((.0235*cos(t), .0115*sin(t)) for t in np.linspace(0, 2*pi, 33)[:-1])], -.02, .02, green)
    K.cut(lid, K.move(hole, (0, -.2175, -.0072), (26, 0, 0)))
    K.box_uv(lid, .2)
    K.move(lid, (0, .014, .2473-HINGE), (np.degrees(np.arctan(RISE)), 0, 0))
    return K.cut_up(parts)+[lid], dict(lid=K.hinged(lid, (0, -.014, HINGE), (0., round(1.562+gives, 4)), axis=(-1., 0., 0.),
            **dict(hinge(.13, .19), friction=.025, damping=.0005)))


@K.model
def compost_things():
    """What stands on the counter beside the white pail (15h-36m): a steel bowl with a green squeezer, an open saucepan, a steel shaker, a sieve lying on its side, washing-up liquid, a black cable from the socket over the edge. Places in the kitchen's frame."""
    m = _stuff()
    steel, black, lime = m['steel'], m['black'], K.material('narrow_lime', (.16, .30, .03), .5)
    at = lambda q, x, y: K.move(q, (x, y, .0004))
    out = [(.040, 0), (.052, .004), (.070, .022), (.080, .046), (.0850, .0720)]
    parts = [at(K.revolve('bowl', [(0, 0), *out, (.0830, .0720), *((q-.0018, z+.0012) for q, z in out[3:0:-1]), (0, .0020)], steel, 64), -.405, .590),
             at(K.move(K.extrude('squeezer', K.rounded_rect((-.050, -.010), (.050, .010), .008, 4), 0, .014, lime, .003, 2), (.004, 0, .0290), (0, -18, 25)),
                -.405, .590),
             at(K.revolve('pan', [(0, 0), (.068, 0), (.074, .006), (.075, .084), (.0780, .0865), (.0730, .0865), (.0720, .008), (0, .0030)], steel, 72),
                -.415, .800),
             at(_shaker(steel), -.243, .785)]
    parts += [K.sweep('pan_handle',
                      K.smooth([(-.338, .790, .0740), (-.305, .775, .0800), (-.250, .745, .0850), (-.200, .715, .0840)], 5),
                      K.rounded_rect((-.008, -.0022), (.008, .0022), .0015, 2), steel, (0, 0, 1))]
    parts += _strainer('tent', (-.262, .680), .036, (-.190, .660), .0004, m, up=True)
    soap = K.material('narrow_soap_b', (.55, .50, .16), .15)
    parts += [K.move(K.revolve('liquid',
                               [(0, 0), (.034, 0), (.036, .004), (.036, .100), (.028, .125), (.013, .135), (.013, .150), (0, .150)],
                               soap, 36), (-.500, .930, .0004)), K.move(K.revolve('liquid_pump',
                               [(0, 0), (.014, 0), (.014, .018), (.005, .022), (.005, .045), (0, .045)], steel, 20), (-.500,
                               .930, .1506))]
    parts.append(K.sweep('cable', K.smooth([(-.590, .445, .070), (-.560, .455, .040), (-.490, .470, .0075),
            (-.380, .485, .0042), (-.250, .545, .0042), (-.150, .610, .0042), (-.040, .700, .0042), (-.004, .735, .0050),
            (.018, .750, -.030), (.030, .760, -.200)], 8), K.circle(.0036, 10), black, (0, 0, 1)))
    return parts


@K.model
def steel_pan():
    """The steel saucepan without its lid: 187 mm wide, 112 mm high, a long wire handle towards -y, a short one towards +y. Origin under its middle."""
    m = _stuff()
    steel, blue = m['steel'], K.material('narrow_blue', (.03, .05, .35), .4)
    parts = [K.revolve('pan', [(0, 0), (.082, 0), (.090, .006), (.0935, .020), (.0935, .104), (.0965, .1105), (.0965, .112),
                               (.0915, .112), (.0915, .020), (.080, .004),
                               (0, .004)], steel, 72), K.box('pan_label', (-.0060, -.0960, .062), (.0060, -.0937,
                               .072), blue)]
    for i, (s, l) in enumerate(((-1, .180), (1, .160))):
        parts.append(K.sweep(f'pan_handle_{i}', K.smooth([(.013, s*.0950, .088), (.013, s*.125, .094),
                (.011, s*(l-.007), .101), (0, s*l, .1025), (-.011, s*(l-.007), .101), (-.013, s*.125, .094),
                (-.013, s*.0950, .088)], 6), K.circle(.0028, 10), steel, (0, 0, 1)))
    return parts


@K.model
def glass_pan_lid():
    """Its glass lid, 194 mm wide, with a steel rim, a round steel plate and on that a bridge of steel strap, 12 mm wide and 5.6 mm thick, to hold it by: 42 mm high, 78 mm long, along x. Origin in the middle of the plane of the pan's rim. The glass is not transparent here."""
    steel, glass = K.material('narrow_lid_steel', (.62, .61, .59), .18, 1.), K.material('narrow_lid_glass', (.21, .26, .30), .06)
    dark = K.material('narrow_lid_black', (.03, .03, .03), .5)
    dome = [(.0905, .0046), (.080, .0092), (.060, .0160), (.040, .0207), (.020, .0235), (0, .0245)]
    parts = [K.revolve('lid', [(0, .0205), (.020, .0195), (.040, .0168), (.060, .0122), (.080, .0056), (.0865, .0022),
                               (.0868, -.0050), (.0890, -.0050), (.0895, 0), (.0965, 0), (.0970, .0010), (.0970, .0034),
                               (.0962, .0044), *dome], glass, 72)]
    K.paint(parts[0], steel, lambda c, n: c.x*c.x+c.y*c.y > .0888**2)
    parts.append(K.revolve('plate', [(0, .0236), (.020, .0226), (.0405, .0200), (.0420, .0212), (.0415, .0222), (.020, .0252), (0, .0262)], steel, 48))
    way = K.smooth([(-.0365, 0, .0215), (-.0362, 0, .0340), (-.0335, 0, .0480), (-.0240, 0, .0585), (-.0120, 0, .0622),
                    (0, 0, .0628), (.0120, 0, .0622), (.0240, 0, .0585), (.0335, 0, .0480), (.0362, 0, .0340),
                    (.0365, 0, .0215)], 3)
    parts.append(K.sweep('strap', way, [(-.0060, -.0024), (-.0056, -.0028), (0, -.0028), (.0056, -.0028), (.0060, -.0024),
            (.0060, 0), (.0060, .0024), (.0056, .0028), (0, .0028), (-.0056, .0028), (-.0060, .0024),
            (-.0060, 0)], steel, (0, 1, 0)))
    parts.append(K.move(K.revolve('vent', [(0, 0), (.0035, 0), (.0035, .0012), (.0016, .0016), (0, .0010)], dark, 16), (0, -.066, .0142), (12, 0, 0)))
    return parts
