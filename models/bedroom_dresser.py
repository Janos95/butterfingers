"""The bedroom of DROID TRI+52ca9b6a+2023-10-26: a brown wooden hanger, grey slippers, a dresser, the wire shoe rack of shoe_rack.py with a pair of running shoes on it, the bed and the walls."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T


@K.model
def brown_hanger(r=.0025, turn=-7.7):
    """Brown suit hanger, 44 cm along x, its shoulders bowed towards -y; the steel hook stands on the neck (the origin) and opens towards +y; its arc is 8 cm above the neck. turn: the hook turns in
    the wood, by so many degrees."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]/n
    grain = np.clip(.5+.5*np.sin(2*pi*9*y+3*T._noise(n, n, (6, 2), 116))*.6+.4*T._noise(n, n, (60, 3), 117)-.2, 0, 1)
    wood = K.material('bedroom_brown_wood', rough=.28,
                      image=T._save(K.TEX/'bedroom_brown_wood.jpg', T._mix((.33, .135, .075), np.array((.22, .080, .045)), grain)))
    steel = K.material('bedroom_hook', (.80, .79, .76), .22, .9)
    xs = np.array([0, .02, .04, .06, .09, .13, .18, .210, .220])
    zs, ys = [-.018, -.020, -.029, -.043, -.062, -.084, -.112, -.130, -.136], [-.001, -.002, -.006, -.012, -.023, -.036, -.048, -.053, -.054]
    hs, ds = [.036, .036, .033, .029, .025, .023, .021, .018, .010], [.012, .012, .0125, .013, .014, .0155, .016, .014, .008]
    s = np.unique(np.concatenate([np.linspace(-.208, .208, 53), [-.220, -.216, .216, .220]]))
    from models.shoe_rack import _curve
    z, y, h, d = (_curve(abs(s), xs, v) for v in (zs, ys, hs, ds))
    loops = []
    for i, x in enumerate(s):
        a = np.arctan2(z[min(i+1, len(s)-1)]-z[max(i-1, 0)], s[min(i+1, len(s)-1)]-s[max(i-1, 0)])*.8            # each section stands across the shoulder
        loops.append([(x-v*sin(a), y[i]+u, z[i]+v*cos(a)) for u, v in K.rounded_rect((-d[i]/2, -h[i]/2), (d[i]/2, h[i]/2), min(d[i], h[i])*.42, 3)])
    body = K.box_uv(K.loft('wood', loops, wood), 3.)
    hook = [(0, -.006), (0, .003), (-.003, .015), (-.012, .033), (-.0205, .048), (-.0225, .060), (-.0150, .0735),
            (0, .0800), (.0155, .0775), (.0262, .0690), (.0292, .0610)]
    path = K.smooth([(0, h_, v) for h_, v in hook], 3)
    bud = K.move(K.revolve('bud', [(0, -.004), (.0030, -.003), (.0040, 0), (.0030, .003), (0, .004)], steel, 12), (0, .0293, .0585))
    return [body]+[K.move(p, (0, 0, 0), (0, 0, turn)) for p in (K.sweep('hook', path, K.circle(r, 8), steel, (1, 0, 0)), bud)]


def _slipper(side):
    felt, lining = K.material('bedroom_felt', (.42, .41, .42), .95), K.material('bedroom_fleece', (.62, .61, .58), .98)
    sole = K.material('bedroom_slipper_sole', (.10, .10, .11), .8)
    X = np.array([0, .006, .020, .050, .100, .150, .200, .240, .266, .280])
    W = np.array([.010, .026, .038, .043, .043, .048, .054, .050, .034, .008])
    H = np.array([.045, .052, .056, .056, .062, .078, .070, .056, .042, .026])
    w, h = (lambda x: np.interp(x, X, W)), (lambda x: np.interp(x, X, H))
    out = [(x, w(x)) for x in np.linspace(0, .28, 40)]+[(x, -w(x)) for x in np.linspace(.28, 0, 40)]
    base = K.extrude('slipper_sole', out, 0, .012, sole)
    q = np.linspace(0, pi, 15)
    loops = [[(x, w(x)*.985*(1 if cos(a) > 0 else -1)*abs(cos(a))**.6, .0122+(h(x)-.0122)*sin(a)**.6) for a in q] for x in np.linspace(.001, .279, 48)]
    upper = K.loft('slipper_upper', loops, felt)
    g = np.linspace(.016, .150, 20)
    k = lambda x: (w(x)-.010)*np.clip(1-((x-.083)/.069)**6, .05, 1)**.5
    upper = K.cut(upper, K.loft('slipper_hole', [[(x, k(x), z) for x in g]+[(x, -k(x), z) for x in g[::-1]] for z in (.022, .05, .12)], lining))
    return [base, upper]


@K.model
def slippers():
    """A pair of grey felt slippers side by side, heels at x = 0, toes towards +x, 28 cm; the left one at y = 0, the other at y = -.115."""
    return _slipper(1)+[K.move(p, (.012, -.112, 0), (0, 0, -3)) for p in _slipper(-1)]


@K.model
def bedroom_paperback(size=(.200, .133, .027)):
    """Thick paperback lying on its back, corner at the origin."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]/n
    c = T._mix((.88, .84, .74), np.array((.72, .36, .17)), np.clip(1.6-9*((x-.52)**2+(y-.45)**2*1.6), 0, 1)*T._noise(n, n, (5, 5), 118)*1.5)
    c = np.where((x < .10)[..., None], (.10, .08, .07), np.where((x > .87)[..., None], (.36, .29, .10), c))
    cover = K.material('bedroom_cover', rough=.35, image=T._save(K.TEX/'bedroom_cover.jpg', c))
    page = K.material('bedroom_pages', (.90, .84, .70), .9)
    a, b, h = size
    top = K.box('cover', (0, 0, h-.0012), (a, b, h), cover)
    K.fit_uv(top, (0, 0), (a, b))
    return [K.box('pages', (.001, .002, .0011), (a-.001, b-.0012, h-.0014), page), top, K.box('back', (0, 0, 0), (a, b, .001), page)]


@K.model
def bedroom_green_bottle(r=.0245, h=.105):
    """Small green bottle of talcum powder with a screw cap."""
    green, cap = K.material('bedroom_green', (.05, .55, .36), .35), K.material('bedroom_green_cap', (.10, .66, .47), .4)
    body = K.revolve('bottle', [(0, 0), (r-.002, 0), (r, .003), (r, .066), (r-.003, .073), (.0135, .078), (0, .078)], green, 36)
    return [body, K.revolve('cap', [(0, .0782), (.0165, .0782), (.0170, .100), (.0160, h), (0, h)], cap, 36)]


def _dark_wood():
    n = 1024
    y = np.linspace(0, 1, n, endpoint=False)[:, None]
    t = .5*(.5+.5*np.sin(2*pi*10*y+5*T._noise(n, n, (5, 1), 119)))+.5*T._noise(n, n, (90, 3), 120)
    return K.material('bedroom_dark_wood', rough=.25,
                      image=T._save(K.TEX/'bedroom_dark_wood.jpg', T._mix((.155, .085, .060), np.array((.085, .045, .033)), np.clip(t, 0, 1))))


@K.model
def dark_dresser(length=.92, depth=.56, high=.8130, r=.045):
    """Dark chest of drawers; z = 0 its top, the front edge along x at y = 0, the back at y = depth."""
    wood, brass = _dark_wood(), K.material('bedroom_brass', (.30, .23, .12), .4, .7)
    top = K.box_uv(K.extrude('top', K.rounded_rect((0, 0), (length, depth), r, 8), -.022, 0, wood, .003, 2), .8)
    parts = [top, K.box_uv(K.box('case', (.03, .030, .06-high), (length-.03, depth-.02, -.0222), wood), .8),
             K.box('plinth', (.015, .012, -high), (length-.015, depth-.02, .0598-high), wood, .006, 2)]
    for i in range(4):
        z = -.215-.18*i
        parts.append(K.box_uv(K.box(f'drawer_{i}', (.05, .018, z), (length-.05, .0298, z+.165), wood, .004, 2), .8))
        for j, x in enumerate((.24, length-.24)):
            parts.append(K.sweep(f'pull_{i}{j}', K.smooth([(x-.045, .0185, z+.095), (x-.040, .004, z+.085),
                    (x, -.004, z+.070), (x+.040, .004, z+.085),
                    (x+.045, .0185, z+.095)], 4), K.circle(.0035, 8), brass, (0, 0, 1)))
    return parts


@K.model
def loaded_rack(heels=((.235, .022, 0.), (.340, -.088, 1.73)), turn=-20):
    """The black wire shoe rack with a pair of grey and blue running shoes on its lower shelf, the left one's heel out over the front rail, as one thing. Frame: as black_shoe_rack.
    heels: place of each heel along the rack and across it, and by how many degrees the shoe leans to its toe, right shoe first. turn: how far the toes point to the rack's right end."""
    from models.shoe_rack import LOW, black_shoe_rack, sneaker
    parts = black_shoe_rack()
    for i, (v, u, nose) in enumerate(heels):
        for p in sneaker(1-2*i, pair='navy'):
            p.name = f'shoe{i}_{p.name}'
            parts.append(K.move(p, (u, v, LOW+(.0094 if nose else .0030)), (0, nose, turn)))
    return parts


def _dots():
    n, rng = 1024, np.random.default_rng(116)
    y, x = np.mgrid[0:n, 0:n]/n
    c = np.ones((n, n, 3))*(.90, .89, .84)
    ink = [(.42, .55, .53), (.66, .49, .50), (.72, .72, .52), (.47, .50, .50), (.70, .66, .60)]
    for i in range(6):
        for j in range(6):
            u, v, r = (i+.5+.25*rng.uniform(-1, 1))/6, (j+.5*(i % 2)+.25+.2*rng.uniform(-1, 1))/6 % 1, rng.uniform(.050, .080)
            d = np.hypot((x-u+.5) % 1-.5, (y-v+.5) % 1-.5)
            c = T._mix(c, np.array(ink[rng.integers(5)]), np.clip((r-d)/.003, 0, 1)*(.65+.35*T._noise(n, n, (30, 30), 2)))
    return K.material('bedroom_dots', rough=.95, image=T._save(K.TEX/'bedroom_dots.jpg', c))


@K.model
def pale_bedroom(ground=-.875):
    """The room, in the world's frame: pale walls, brown carpet, bed with a dotted cover to the left (+y), a small white shelf at the right wall, a picture, a blue-grey doorway with a louvred door."""
    wall, carpet = K.material('bedroom_wall', (.72, .71, .67), .9), K.material('bedroom_carpet', (.36, .29, .22), .97)
    trim = K.material('bedroom_trim', (.86, .85, .82), .5)
    parts = [K.box('floor', (-2.2, -1.42, ground-.05), (2.6, 3.0, ground), carpet),
             K.box('wall_right', (-2.2, -1.5, ground+.0002), (2.6, -1.4202, 1.75), wall),
             K.box('wall_left', (-2.2, 3.0002, ground), (2.6, 3.1, 1.75), wall),
             K.box('wall_back', (-2.3, -1.5, ground), (-2.2002, 3.1, 1.75), wall),
             K.box('ceiling', (-2.3, -1.5, 1.7502), (2.7, 3.1, 1.80), trim),
             K.box('base_right', (-2.2, -1.4200, ground+.0002), (2.5998, -1.405, ground+.10), trim, .003, 1)]
    # the far wall with the doorway
    parts += [K.box('far_a', (2.6002, 1.35, ground), (2.7, 3.1, 1.75), wall),
              K.box('far_b', (2.6002, -1.5, ground), (2.7, .45, 1.75), wall),
              K.box('beyond', (3.4, .0, ground), (3.5, 1.9, 1.75), K.material('bedroom_blue_room', (.36, .41, .58), .9))]
    parts += [K.box(f'jamb_{i}', (2.575, y, ground+.0002), (2.6000, y+.07, 1.25), trim, .003, 1) for i, y in enumerate((.38, 1.35))]
    louvre = [K.box('louvre_l', (2.18, .30, ground+.0002), (2.215, .36, 1.18), trim, .002, 1),
              K.box('louvre_r', (2.18, -.34, ground+.0002), (2.215, -.28, 1.18), trim, .002, 1)]
    louvre += [K.move(K.box(f'slat_{i}', (-.004, -.2798, -.022), (.004, .2998, .022), trim), (2.1975, 0, ground+.10+.05*i), (0, 28, 0)) for i in range(38)]
    parts += louvre
    gilt = K.material('bedroom_gilt', (.46, .33, .14), .45, .3)
    parts += [K.box('frame', (2.572, 1.72, .35), (2.6000, 2.10, .95), gilt, .008, 2),
              K.box('picture', (2.5700, 1.78, .41), (2.5718, 2.04, .89), K.material('bedroom_picture', (.17, .20, .13), .7))]
    sheet, pine, white = _dots(), K.material('bedroom_pine', (.72, .54, .33), .6), K.material('bedroom_pillow', (.36, .60, .68), .9)
    parts += [K.box('bed_base', (.10, .98, ground+.0002), (2.05, 2.55, ground+.30), pine, .006, 1),
              K.box_uv(K.box('bed', (.06, .93, ground+.3002), (2.06, 2.60, ground+.60), sheet, .05, 4), 1.35),
              K.box('headboard', (2.07, .95, ground+.0002), (2.11, 2.58, ground+.98), pine, .01, 2)]
    parts += [K.move(K.box_uv(K.box(f'pillow_{i}', (-.24, -.33, -.09), (.24, .33, .09), m, .08, 5), 1.35),
                     (1.77, y, ground+.74), (0, -32, 0)) for i, (y, m) in enumerate(((1.36, sheet), (2.10, white)))]
    lit = K.material('panel_light', (1., .98, .95), .5, emit=9.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.72), (x+.70, y+.70, 1.7500), lit) for i, (x, y) in enumerate(((.10, -.60), (.10, 1.10), (-1.4, .20), (1.50, .30)))]
    sky = K.material('bedroom_window', (.93, .96, 1.), .4, emit=1.8)
    parts += [K.box('window', (-1.5, 2.985, -.05), (-.1, 3.0000, 1.35), sky), K.box('sill', (-1.6, 2.90, -.12), (0, 3.0000, -.0502), trim, .004, 1)]
    # the small shelf by the right wall
    parts += [K.box(f'shelf_leg_{i}', (x, y, ground+.0002), (x+.03, y+.03, -.03), trim, .002,
                    1) for i, (x, y) in enumerate(((-.02, -1.39), (.30, -1.39), (-.02, -1.13), (.30, -1.13)))]
    parts += [K.box(f'shelf_{i}', (-.03, -1.40, z), (.34, -1.09, z+.018), trim, .002, 1) for i, z in enumerate((-.0298, -.25, -.47, -.69))]
    return parts
