"""Room and things of DROID's IPRL kitchen 41a1536a (October and November 2023): a corner of speckled stone counters, a black coil stove between them, maple cupboards.

The kitchen's own frame, used by dark_room, black_range and models/scenes/dark_kitchen.py: x along the wall to the right, y into the wall, z = 0 the counter's top.
The origin lies in the middle of the stove, below the upper front edge of its back panel. Measured in the recording of 2023-10-30-18h-37m-20s in both room cameras (rays within 1 to 3 mm)."""
from math import cos, radians, sin

import numpy as np

from models import kit as K, textures as T

GROUND = -.91


def _speckled(path):
    """Pale grey-green engineered stone with brown and grey chips of 2 to 6 mm. One tile = .45 m."""
    n = 1024
    chips = T._noise(n, n, (90, 90), 2)
    fine = T._noise(n, n, (190, 190), 2)
    rgb = T._mix([.60, .585, .50], [.70, .685, .60], T._noise(n, n, (14, 14), 4))
    rgb = T._mix(rgb, np.array([.33, .30, .23]), np.clip((chips-.66)*9, 0, 1))
    rgb = T._mix(rgb, np.array([.25, .23, .19]), np.clip((fine-.74)*8, 0, 1))
    return T._save(path, rgb)


def _maple(path):
    n = 1024
    v = T._noise(n, n, (3, 60), 4)
    w = T._noise(n, n, (10, 220), 3)
    return T._save(path, T._mix([.74, .575, .40], [.82, .67, .49], np.clip(.6*v+.4*w, 0, 1)))


def _boards(path):
    n, k = 1024, 8
    y, x = np.mgrid[0:n, 0:n]
    row = y*k//n
    tone = np.random.default_rng(5).uniform(.8, 1.15, k)[row]
    rgb = T._mix([.42, .27, .15], [.62, .43, .26], np.clip(.5*T._noise(n, n, (80, 4), 4)+.5*T._noise(n, n, (200, 8), 3), 0, 1))*tone[..., None]
    rgb[(y % (n//k)) < 2] *= .5
    return T._save(path, rgb)


def _mats():
    return dict(stone=K.material('dark_kitchen_stone', rough=.30, image=_speckled(K.TEX/'dark_kitchen_stone.jpg')),
                maple=K.material('dark_kitchen_maple', rough=.45, image=_maple(K.TEX/'dark_kitchen_maple.jpg')),
                steel=K.material('dark_kitchen_steel', (.66, .66, .65), .28, .9),
                white=K.material('dark_kitchen_white', (.86, .86, .84), .8),
                wall=K.material('dark_kitchen_wall', (.84, .84, .82), .85),
                black=K.material('dark_kitchen_black', (.022, .022, .024), .16), dull=K.material('dark_kitchen_dull', (.035, .035, .038), .45))


def _uv(ob, scale=.45):
    K.box_uv(ob, scale)
    return ob


def _pull(name, x, y, z0, z1, mat, out=.032):
    """Upright steel bar on two posts in front (-y) of a door."""
    bar = K.move(K.revolve(name, [(0, z0), (.0055, z0), (.0055, z1), (0, z1)], mat, 14), (x, y-out, 0))
    return [bar]+[K.box(f'{name}_{i}', (x-.004, y-out+.0052, z-.004), (x+.004, y-.0002, z+.004), mat) for i, z in enumerate((z0+.04, z1-.04))]


@K.model
def dark_room(led=9., lamp=5., left=-1.233, right=1.868, sink=True):
    """Counters left and right of the stove, one more along the right wall, cupboards above and below, the hood, walls and floor. led: the light strips under the cupboards."""
    m = _mats()
    stone, maple, steel, white, wall = (m[k] for k in ('stone', 'maple', 'steel', 'white', 'wall'))
    back, front, run = .125, -.525, right-.64               # the wall, the counter's edge, the edge of the counter along the right wall
    parts = [_uv(K.box('counter_left', (left+.0005, front, -.038), (-.3815, back-.0005, 0), stone, .008, 3))]
    if sink:
        parts += [_uv(K.box('counter_right', (.3815, front, -.038), (right-.0005, back-.0005, 0), stone, .006, 2)),
                  _uv(K.box('counter_mid', (run, -.78, -.038), (right-.0005, front-.0004, 0), stone, .003, 1)), _uv(K.box('counter_lip', (run, -1.50, -.038), (run+.10, -.7804, 0), stone, .003, 1)),
                  _uv(K.box('counter_ledge', (right-.10, -1.50, -.038), (right-.0005, -.7804, 0), stone, .003, 1)), _uv(K.box('counter_end', (run, -2.2, -.038), (right-.0005, -1.5004, 0), stone, .003, 1)),
                  K.box('basin', (run+.09, -1.51, -.24), (right-.09, -.77, -.22), steel), K.box('basin_a', (run+.09, -1.51, -.2198), (run+.0998, -.77, -.0385), steel),
                  K.box('basin_b', (right-.0998, -1.51, -.2198), (right-.09, -.77, -.0385), steel), K.box('basin_c', (run+.1, -.7798, -.2198), (right-.1, -.77, -.0385), steel),
                  K.box('basin_d', (run+.1, -1.51, -.2198), (right-.1, -1.5002, -.0385), steel),
                  K.sweep('tap', K.smooth([(right-.05, -1.14, .0003), (right-.05, -1.14, .20), (right-.07, -1.14, .27), (right-.14, -1.14, .30), (right-.21, -1.14, .27), (right-.23, -1.14, .20)], 5), K.circle(.012, 14), steel, (0, 1, 0))]
    else:
        parts.append(_uv(K.extrude('counter_right', [(.3815, front), (run, front), (run, -2.2), (right-.0005, -2.2), (right-.0005, back-.0005), (.3815, back-.0005)], -.038, 0, stone, .006, 2)))
    parts += [_uv(K.box('splash', (left+.0005, back-.0004, .0004), (right-.0125, back+.012, .600), stone)), _uv(K.box('splash_side', (left+.0005, front+.02, .0004), (left+.0195, back-.0008, .100), stone, .002, 1)),
              _uv(K.box('splash_right', (right-.012, -2.2, .0004), (right-.0004, back+.012, .600), stone))]
    # lower cupboards
    f = front+.035
    parts += [K.box('body_left', (left+.0005, f, GROUND+.09), (-.3815, back-.001, -.0385), white), K.box('body_right', (.3815, f, GROUND+.09), (run+.04, back-.001, -.0385), white),
              K.box('body_run', (run+.04, -2.2, GROUND+.09), (right-.0008, -1.53 if sink else f-.0005, -.0385), white)]
    if sink:
        parts.append(K.box('body_sink', (run+.04, -1.5295, GROUND+.09), (right-.0008, f-.0005, -.245), white))
        parts.append(K.box('body_run_front', (run+.04, -1.5295, -.2445), (run+.07, f-.0005, -.0385), white))
    for i, (a, b) in enumerate(((left+.004, -.810), (-.806, -.385))):
        parts += [_uv(K.box(f'drawer_l{i}', (a, f-.019, -.190), (b, f-.0003, -.044), maple, .002, 1), .6), _uv(K.box(f'door_l{i}', (a, f-.019, GROUND+.10), (b, f-.0003, -.194), maple, .002, 1), .6)]
        x = b-.045 if i == 0 else a+.045
        parts += _pull(f'pull_l{i}', x, f-.019, -.40, -.215, steel)
    for i, (a, b) in enumerate(((.385, .803), (.807, run+.018))):
        parts += [_uv(K.box(f'drawer_r{i}', (a, f-.019, -.190), (b, f-.0003, -.044), maple, .002, 1), .6), _uv(K.box(f'door_r{i}', (a, f-.019, GROUND+.10), (b, f-.0003, -.194), maple, .002, 1), .6)]
        x = b-.045 if i == 0 else a+.045
        parts += _pull(f'pull_r{i}', x, f-.019, -.40, -.215, steel)
    for i, (a, b) in enumerate(((-1.0, -.555), (-1.45, -1.004), (-1.9, -1.454))):
        parts.append(_uv(K.box(f'door_s{i}', (run+.021, a, GROUND+.10), (run+.0397, b, -.044), maple, .002, 1), .6))
    # upper cupboards: doors, a white bottom set back by 25 mm, the light strip
    low, high, d = .575, 1.42, -.175
    lamp_m = K.material('dark_kitchen_led', (1., .97, .90), .5, emit=led) if led else white
    for n, a, b, doors in (('l', left+.0005, -.3965, ((left+.004, -.827), (-.823, -.400))), ('r', .386, right-.0005, ((.389, .800), (.804, 1.215), (1.219, right-.335)))):
        parts += [_uv(K.box(f'upper_{n}', (a, d+.0195, low+.025), (b, back-.0003, high), maple), .6), K.box(f'under_{n}', (a+.018, d+.045, low+.0205), (b-.018, back-.002, low+.0247), white)]
        for i, (p, q) in enumerate(doors):
            parts.append(_uv(K.box(f'upper_door_{n}{i}', (p, d, low), (q, d+.0192, high-.002), maple, .002, 1), .6))
            parts += _pull(f'upper_pull_{n}{i}', q-.045 if (i % 2 == 0) == (n == 'l') else p+.045, d, low+.06, low+.30, steel)
        parts.append(_uv(K.box(f'upper_end_{n}', ((b-.0178) if n == 'l' else a, d+.0195, low), (b if n == 'l' else a+.0178, back-.0003, low+.0247), maple), .6))
        parts.append(K.box(f'led_{n}', (a+.10, d+.060, low+.006), (b-.10, d+.085, low+.0202), lamp_m, .002, 1))
    c = right-.335
    parts += [_uv(K.box('upper_run', (c+.0195, -2.2, low+.025), (right-.0125, d-.001, high), maple), .6), K.box('under_run', (c+.045, -2.19, low+.0205), (right-.0125, d-.001, low+.0247), white),
              K.box('led_run', (c+.060, -2.05, low+.006), (c+.085, -.30, low+.0202), lamp_m, .002, 1)]
    for i, (a, b) in enumerate(((-.60, -.180), (-1.03, -.604), (-1.46, -1.034), (-1.89, -1.464))):
        parts.append(_uv(K.box(f'upper_door_s{i}', (c, a, low), (c+.0192, b, high-.002), maple, .002, 1), .6))
    # hood, and the short cupboard above it
    hood = K.material('dark_kitchen_hood', (.30, .30, .29), .35, .5)
    parts.append(K.extrude('hood', [(back-.001, .640), (back-.001, .800), (-.375, .800), (-.375, .725), (-.345, .705)], -.379, .379, hood, .003, 1, axes='yzx'))
    parts.append(_uv(K.box('hood_cupboard', (-.394, d+.0195, .8005), (.3835, back-.001, high), maple), .6))
    for i, (a, b) in enumerate(((-.392, -.002), (.002, .381))):
        parts.append(_uv(K.box(f'hood_door_{i}', (a, d, .806), (b, d+.0192, high-.002), maple, .002, 1), .6))
    # shell of the room: open towards the arm's side only behind the far wall
    y0, h = -2.9, 1.55
    parts += [_uv(K.box('floor', (left-.1, y0-.1, GROUND-.05), (right+.1, back+.12, GROUND), K.material('dark_kitchen_floor', rough=.4, image=_boards(K.TEX/'dark_kitchen_floor.jpg'))), 1.1),
              K.box('wall_back', (left-.1, back+.0124, GROUND+.0002), (right+.1, back+.10, h), wall), K.box('wall_left', (left-.1, y0, GROUND+.0002), (left, back+.0122, h), wall),
              K.box('wall_right', (right, y0, GROUND+.0002), (right+.1, back+.0122, h), wall), K.box('wall_far', (left, y0-.1, GROUND+.0002), (right, y0-.0002, h), wall),
              K.box('ceiling', (left-.1, y0-.1, h+.0002), (right+.1, back+.1, h+.06), white),
              K.box('ceiling_lamp', (-.35, -1.85, h-.045), (.35, -1.35, h), K.material('dark_kitchen_lamp', (1., .96, .90), .5, emit=lamp), .01, 2)]
    return K.cut_up(parts)


def _coil(name, r, x, y, m):
    """Electric coil: flat-topped rings 17 mm above the hob in a shiny black dish, with the steel cap in the middle. Top at .048."""
    pan = K.material('dark_kitchen_dish', (.05, .05, .052), .10, .6)
    coil = K.material('dark_kitchen_coil', (.13, .13, .135), .45, .5)
    parts = [K.revolve(name+'_dish',
                       [(.012, .0303), (r+.012, .0303), (r+.021, .0303), (r+.020, .0345), (r+.014, .0355), (r+.008, .0335), (.012, .0318)],
                       pan, 72)]
    q = r
    i = 0
    while q > .030:
        parts.append(K.revolve(f'{name}_ring_{i}', [(q-.0095, .0400), (q-.0078, .0382), (q-.0020, .0382), (q, .0400),
                (q, .0466), (q-.0014, .0480), (q-.0081, .0480), (q-.0095, .0466)], coil, 72))
        q, i = q-.0145, i+1
    parts.append(K.revolve(name+'_cap', [(0, .0325), (.019, .0325), (.021, .0440), (.019, .0452), (0, .0456)],
                           K.material('dark_kitchen_cap', (.70, .69, .66), .25, .9), 32))
    for k in range(3):                                   # the three-armed rest under the rings
        a = radians(90+120*k)
        w = .0016
        d, n = np.array([cos(a), sin(a)]), np.array([-sin(a), cos(a)])
        pts = [tuple(d*u+n*v) for u, v in ((.0215, -w), (r-.001, -w), (r-.001, w), (.0215, w))]
        parts.append(K.extrude(f'{name}_rest_{k}', pts, .0340, .0381, coil))
    return [K.move(p, (x, y, 0)) for p in parts]


@K.model
def black_range():
    """Black electric stove, 76 cm: hob with a raised rim, four coils (two of 20 cm, two of 15 cm), back panel with four knobs and a display, oven door below."""
    m = _mats()
    black, dull = m['black'], m['dull']
    w, f = .3785, -.565
    parts = [K.box('hob', (-w, f, -.020), (w, .035, .0300), black, .003, 2), K.box('body', (-w+.003, f+.035, GROUND+.02), (w-.003, .10, -.0202), dull)]
    for n, lo, hi in (('front', (-w, f, .0302), (w, f+.028, .0400)), ('left', (-w, f+.0282, .0302), (-w+.022, -.052, .0400)), ('right', (w-.022, f+.0282, .0302), (w, -.052, .0400))):
        parts.append(K.box('rim_'+n, lo, hi, black, .003, 2))
    parts.append(K.extrude('panel', [(.055, .0302), (-.018, .0302), (-.018, .115), (-.046, .130), (0, .3290), (.008, .3335), (.055, .3335)], -.3755, .3755, black, .002, 1, axes='yzx'))
    # what stands on the slanted face: s = across, t = height; the face leans back by 46 mm on 199 mm
    knob, mark, glass = K.material('dark_kitchen_knob', (.05, .05, .055), .3), K.material('dark_kitchen_mark', (.75, .76, .75), .5), K.material('dark_kitchen_display', (.012, .012, .014), .08)
    lean = np.degrees(np.arctan2(.046, .199))

    def on(ob, s, t):
        return K.move(ob, (s, -.046+.046*(t-.130)/.199, t), rot=(-lean, 0, 0))
    for i, s in enumerate((-.3125, -.2378, .2296, .3031)):
        d = K.move(K.revolve(f'knob_{i}', [(0, .0002), (.023, .0002), (.022, .016), (.019, .020), (0, .020)], knob, 28), rot=(90, 0, 0))
        grip = K.box(f'knob_grip_{i}', (-.004, -.030, -.020), (.004, -.0202, .020), knob, .0015, 2)
        parts += [on(d, s, .262), on(grip, s, .262), on(K.box(f'knob_mark_{i}', (-.006, -.0008, -.005), (.006, -.0002, .005), mark), s, .216)]
        parts += [on(K.box(f'tick_{i}_{k}', (.030*sin(a)-.0012, -.0008, .030*cos(a)-.0012), (.030*sin(a)+.0012, -.0002, .030*cos(a)+.0012), mark), s, .262) for k, a in enumerate(np.radians((-120, -60, 0, 60, 120)))]
    parts += [on(K.box('display', (-.115, -.0012, -.050), (.115, -.0002, .055), glass), 0, .270), on(K.box('logo', (-.034, -.0008, -.0035), (.034, -.0002, .0035), mark), 0, .2105)]
    parts += [on(K.box(f'key_{i}', (s-.008, -.0018, z-.0018), (s+.008, -.0013, z+.0018), mark), 0, .270) for i, (s, z) in enumerate(((-.085, .015), (-.055, .015), (-.085, -.015), (-.055, -.015), (0, 0), (.055, .015), (.085, .015), (.055, -.015), (.085, -.015)))]
    for n, r, x, y in (('fl', .0985, -.222, -.415), ('bl', .0750, -.236, -.178), ('br', .0985, .211, -.190), ('fr', .0750, .214, -.420)):
        parts += _coil(n, r, x, y, m)
    parts += [K.box('oven_door', (-w+.004, f+.004, -.66), (w-.004, f+.0348, -.115), black, .006, 2), K.box('oven_window', (-.24, f+.0030, -.50), (.24, f+.0038, -.25), glass),
              K.box('oven_top', (-w+.004, f+.010, -.110), (w-.004, f+.0348, -.0204), dull, .003, 1), K.box('oven_drawer', (-w+.004, f+.006, -.85), (w-.004, f+.0348, -.667), black, .005, 2)]
    path = K.smooth([(-.33, f+.0036, -.150), (-.32, f-.030, -.146), (-.20, f-.050, -.143), (0, f-.055, -.142), (.20, f-.050, -.143), (.32, f-.030, -.146), (.33, f+.0036, -.150)], 5)
    parts.append(K.sweep('oven_handle', path, K.circle(.0115, 14), dull, (0, 0, 1)))
    return K.cut_up(parts)


@K.model
def dark_saucepan(r=.0946, body=.0905, height=.086, handle=.163):
    """Dark grey coated saucepan, 18 cm, with a step under the rim for its lid and one long soft handle along +x that rises a little."""
    grey = K.material('dark_kitchen_pan_grey', (.105, .108, .118), .40, .35)
    inside = K.material('dark_kitchen_pan_inside', (.03, .03, .032), .35)
    bright = K.material('dark_kitchen_pan_rim', (.66, .66, .66), .2, .9)
    grip = K.material('dark_kitchen_pan_handle', (.20, .22, .25), .55)
    h, b, t = height, body, .0022
    out = [(0, 0), (.045, 0), (b-.010, 0), (b-.003, .002),
           (b, .009)]+[(b, z) for z in np.linspace(.020, h-.016, 6)]+[(b+.0006, h-.010), (r-.0012, h-.0055), (r, h-.0035),
           (r, h-.0008), (r-.0007, h)]
    rim = [(r-.0014, h), (r-.0020, h-.0004), (r-.0024, h-.0018), (b-t+.0010, h-.0020), (b-t, h-.0030)]
    inn = [(b-t, z) for z in np.linspace(h-.012, .014, 6)]+[(b-t-.003, .0062), (b-t-.010, .0042), (.045, .0040), (0, .0040)]
    pan = K.revolve('pan', out+rim+inn, grey, 64)
    K.paint(pan, inside, lambda c, n: c.z > .003 and c.z < h-.0031 and (c.x*n.x+c.y*n.y < 0 or n.z > .5))
    K.paint(pan, bright, lambda c, n: c.z > h-.0045 and c.x**2+c.y**2 > (b-t+.0005)**2)
    z = h-.017
    path = K.smooth([(b-.0010, 0, z), (b+.020, 0, z+.001), (b+.060, 0, z+.006), (b+.120, 0, z+.013), (b+handle-.012, 0, z+.017), (b+handle, 0, z+.0165)], 5)
    n = len(path)
    loops = []
    for i, p in enumerate(path):
        u = i/(n-1)
        wide, tall = (.0085+.0060*min(1, u*2.2))*(1 if u < .93 else .72), .0072 if u < .93 else .0048
        loops.append([(p[0], wide*(1 if c > 0 else -1)*abs(c)**.7, p[2]+tall*(1 if s > 0 else -1)*abs(s)**.8) for c, s in K.circle(1., 20)])
    return [K.join(pan, K.loft('handle', loops, grip))]


@K.model
def dark_glass_lid(r=.0910, dome=.017, knob=.0216, tall=.0515, skirt=.0275, neck=.0175, drop=.004):
    """Domed glass lid with a steel band and a black knob: a wide foot, a neck and a thick round head of 2*knob. z = 0 is the lower face of the band.
    Our pictures know no glass: a pale, shiny, solid dome."""
    glass, band = K.material('dark_kitchen_glass', (.27, .285, .285), .06), K.material('dark_kitchen_band', (.72, .72, .71), .18, .95)
    black = K.material('dark_kitchen_knob_black', (.045, .045, .052), .45)
    a, t = r-.0045, .0038

    def h(q):
        return .0052+dome*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.010, a-.010, 9)), (a-.0050, -drop), (a-.0018, -drop), (a-.0014, 0)]
    line += [(r-.0008, 0), (r, .0008), (r, .0046), (r-.0010, .0056), (a+.0004, .0060), (a-.0002, h(a-.0002)),
             *((q, h(q)) for q in np.linspace(a-.006, .010, 9)), (0, h(0))]
    lid = K.revolve('lid', line, glass, 48)                 # not finer: 96 made over 128 contacts on the pan's rim while the jaws push
    K.paint(lid, band, lambda c, n: (c.x**2+c.y**2)**.5 > a-.0004 or c.z < -.0004)
    z, k = h(0), knob
    head = K.revolve('knob', [(0, z-.0030), (skirt-.003, z-.0030), (skirt, z-.0010), (skirt-.0010, z+.0020),
                              (neck+.003, z+.0055), (neck, z+.0085), (neck+.0005, z+.0110), (k-.0012, z+.0140),
                              (k, z+.0160), (k, tall-.0110),
                              (k-.0010, tall-.0050), (k-.0045, tall-.0014), (k-.0100, tall-.0002), (0, tall)], black, 72)
    lid = K.join(lid, head)
    lid.name = 'lid'
    return [lid]


@K.model
def black_microwave(size=(.476, .33, .249)):
    """Black microwave with a steel frame, a steel bar for a handle and a keypad on the right. Stands on z = 0, its front at y = 0, x from the left edge."""
    w, d, h = size
    black = K.material('dark_kitchen_mw_black', (.025, .025, .027), .30)
    steel = K.material('dark_kitchen_mw_steel', (.55, .54, .52), .30, .85)
    glass = K.material('dark_kitchen_mw_glass', (.012, .012, .013), .07)
    key, green = K.material('dark_kitchen_mw_key', (.62, .62, .60), .5), K.material('dark_kitchen_mw_green', (.10, .95, .30), .5, emit=1.2)
    k, f = .125, .012                                     # width of the keypad, height of the feet
    body = K.box('mw_body', (.002, .0205, f), (w-.002, d, h-.001), black, .004, 2)
    feet = [K.box(f'mw_foot_{i}', (x, y, 0), (x+.03, y+.03, f-.0002),
                  black) for i, (x, y) in enumerate(((.03, .04), (w-.06, .04), (.03, d-.07), (w-.06, d-.07)))]
    front = [K.box('mw_frame', (0, 0, f-.002), (w-k, .020, h), steel, .003, 2), K.box('mw_glass', (.026, -.0012, .040), (w-k-.004, -.0002, h-.026), glass)]
    front.append(K.box('mw_handle', (w-k-.036, -.040, .030), (w-k-.006, -.030, h-.024), steel, .003, 2))
    front += [K.box(f'mw_post_{i}', (w-k-.030, -.0298, z), (w-k-.012, -.0014, z+.014), steel) for i, z in enumerate((.040, h-.048))]
    pad = [K.box('mw_pad', (w-k+.0005, 0, f-.002), (w, .020, h), steel, .003, 2),
           K.box('mw_pad_glass', (w-k+.004, -.0012, .034), (w-.014, -.0002, h-.026), glass),
           K.box('mw_clock', (w-k+.030, -.0019, h-.052), (w-.034, -.0014, h-.036), green)]
    q = (k-.041)/3
    pad += [K.box(f'mw_key_{i}_{j}', (w-k+.020+q*i, -.0022, .056+.0185*j), (w-k+.020+q*(i+.786), -.0014, .066+.0185*j), key,
                  .0004, 1) for i in range(3) for j in range(7)]
    return [body, *feet, *front, *pad]


@K.model
def fryer(half=.118, deep=.150, height=.31):
    """Tall dark air fryer with rounded corners; its basket handle points to -y."""
    body, lid = K.material('fryer', (.060, .062, .066), .50), K.material('dark_kitchen_fryer_top', (.045, .045, .048), .35)
    grip = K.material('dark_kitchen_fryer_grip', (.03, .03, .032), .4)

    def ring(z, s):
        return [(x*s, y*s, z) for x, y in K.oval(0, 0, half, deep, deep, 3.4, 64)]
    parts = [K.loft('fryer', [ring(0, .90), ring(.012, .95), ring(.05, .97), ring(.16, .99), ring(height-.012, 1.)], body),
             K.loft('fryer_top', [ring(height-.0118, 1.), ring(height-.003, .99), ring(height, .96)], lid)]
    parts += [K.box('fryer_handle', (-.017, -deep-.045, .045), (.017, -deep-.0, .165), grip, .008, 3),
              K.box('fryer_logo', (-.018, -deep-.0004, height-.060), (.018, -deep+.004, height-.055), K.material('dark_kitchen_mark', (.75, .76, .75), .5))]
    return parts



@K.model
def salt_tub(r=.0425, height=.137):
    """Round cardboard tub of sea salt: dark blue, a light blue foot, white lid."""
    dark, light = K.material('dark_kitchen_salt_dark', (.075, .075, .13), .5), K.material('dark_kitchen_salt_light', (.42, .62, .80), .5)
    white = K.material('dark_kitchen_salt_lid', (.92, .92, .91), .45)
    tub = K.revolve('salt', [(0, 0), (r-.001, 0), (r, .001), (r, .036), (r, .0362), (r, height-.009),
                             (r+.0008, height-.0085), (r+.0008, height-.001), (r, height), (0, height)], dark, 64)
    K.paint(tub, light, lambda c, n: c.z < .0361)
    K.paint(tub, white, lambda c, n: c.z > height-.0088)
    return [tub]


@K.model
def clear_spray_bottle(half=.052, thick=.030, height=.262):
    """Clear flat plastic bottle with a white trigger head and a white label; the trigger points to +x."""
    clear, white, print_ = K.material('dark_kitchen_clear', (.66, .70, .70), .10), K.material('dark_kitchen_spray_white', (.92, .92, .91), .4), K.material('dark_kitchen_spray_label', (.86, .88, .88), .5)

    def ring(z, a, b):
        return [(x, y, z) for x, y in K.oval(0, 0, a, b, b, 3., 40)]
    body = K.loft('spray', [ring(0, half*.94, thick*.92), ring(.004, half, thick), ring(.055, half, thick), ring(.110, half, thick), ring(.140, half*.90, thick*.92), ring(.165, half*.62, thick*.72), ring(.185, .0175, .0165), ring(.198, .0150, .0150)], clear)
    K.paint(body, print_, lambda c, n: .012 < c.z < .110 and abs(n.y) > .6)
    head = K.revolve('collar', [(0, .1985), (.0170, .1985), (.0172, .200), (.0165, .222), (0, .222)], white, 32)
    top = K.box('head', (-.030, -.0105, .2222), (.046, .0105, height), white, .006, 3)
    lever = K.sweep('trigger', K.smooth([(.026, 0, .2221), (.034, 0, .210), (.040, 0, .190), (.047, 0, .178)], 4), [(.0075*x, .0030*y) for x, y in K.circle(1., 10)], white, (0, 1, 0))
    return [K.join(body, head), top, lever]


def _flask(name, r, h, neck, shoulder, glass, cap, label=None, cap_h=.022, at=(0, 0)):
    q = [(0, .002), (r*.7, .002), (r-.002, 0), (r, .003), (r, shoulder*.5), (r, shoulder),
         (r*.92, shoulder+(h-shoulder)*.18), (neck+.002, shoulder+(h-shoulder)*.55), (neck, shoulder+(h-shoulder)*.62),
         (neck, h-cap_h), (0, h-cap_h)]
    b = K.revolve(name, q, glass, 32)
    out = [b, K.revolve(name+'_cap', [(0, h-cap_h+.0002), (neck+.003, h-cap_h+.0002), (neck+.003, h-.001), (neck+.002, h), (0, h)], cap, 24)]
    if label:
        out.append(K.revolve(name+'_label', [(r+.0002, shoulder*.18), (r+.0007, shoulder*.18), (r+.0007, shoulder*.82), (r+.0002, shoulder*.82)], label, 32))
    return [K.move(p, (*at, 0)) for p in out]


@K.model
def dark_bottles(places=((.435, .030), (.520, .060), (.590, -.030), (.655, -.050), (.735, -.010), (.660, .070), (.590, .070), (.790, .050))):
    """The crowd of oil, sauce and vinegar bottles by the stove: fixed, only to be seen. places: x and y of each in the kitchen's frame."""
    c = {n: K.material('dark_kitchen_bt_'+n, rgb, r) for n, rgb, r in (('oil', (.72, .60, .22), .1),
                       ('clear', (.70, .73, .71), .08), ('brown', (.16, .07, .03), .1), ('green', (.05, .16, .07), .1),
                       ('yellow', (.90, .76, .10), .4),
                                                               ('red', (.78, .16, .06), .4), ('white', (.90, .90, .88), .4),
                                                               ('gold', (.62, .47, .25), .35),
                                                               ('dark', (.03, .03, .03), .35),
                                                               ('print', (.85, .30, .10), .5))}
    kinds = ((.024, .185, .011, .110, 'oil', 'yellow', 'print'), (.036, .175, .017, .120, 'clear', 'white', None),
             (.034, .270, .0125, .130, 'clear', 'gold', None), (.029, .240, .012, .130, 'brown', 'red', 'print'),
             (.034, .245, .013, .140, 'brown', 'yellow', 'yellow'), (.030, .255, .012, .140, 'green', 'yellow', 'white'),
             (.036, .290, .013, .165, 'green', 'green', 'yellow'), (.029, .265, .012, .150, 'oil', 'dark', 'yellow'))
    parts = []
    for i, ((x, y), (r, h, n, s, g, k, l)) in enumerate(zip(places, kinds)):
        parts += _flask(f'flask_{i}', r, h, n, s, c[g], c[k], c[l] if l else None, at=(x, y))
    return parts


@K.model
def dishes(turn=0.):
    """What stands in the corner on the right: kettle, pink knife block with three knives, stacked blue bowls, a black pan on a white plate. Fixed. In the kitchen's frame."""
    steel, black = K.material('dark_kitchen_kettle', (.35, .34, .35), .22, .9), K.material('dark_kitchen_dull', (.035, .035, .038), .45)
    pink, blue = K.material('dark_kitchen_pink', (.86, .62, .64), .5), K.material('dark_kitchen_bowl_blue', (.38, .56, .60), .35)
    white = K.material('dark_kitchen_plate', (.90, .90, .88), .3)
    parts = [K.move(K.revolve('kettle', [(0, 0), (.078, 0), (.080, .012), (.074, .11), (.062, .205), (.058, .215), (0, .222)], steel, 40), (1.27, .020, 0)),
             K.sweep('kettle_grip',
                     K.smooth([(1.335, .020, .195), (1.375, .020, .185), (1.390, .020, .120), (1.365, .020, .045), (1.351, .020, .035)], 5),
                     [(.010*x, .007*y) for x, y in K.circle(1., 12)], black, (0, 1, 0)),
             K.box('block', (1.52, -.06, 0), (1.66, .07, .175), pink, .010, 3)]
    for i, (x, y) in enumerate(((1.555, .035), (1.60, .0), (1.64, .035))):
        parts.append(K.move(K.box(f'knife_{i}', (-.008, -.011, 0), (.008, .011, .115), black, .004, 2), (x, y, .1755), (0, 6*(i-1), 0)))

    def bowl(name, r, h, mat, at, tilt=0.):
        q = [(0, 0), (.45*r, 0), (.80*r, .38*h), (r, h), (r-.003, h), (.79*r, .40*h), (.43*r, .004), (0, .004)]
        return K.move(K.revolve(name, q, mat, 48), at, (tilt, 0, 0))
    parts += [bowl('stack_a', .100, .085, blue, (1.06, -.15, 0)), bowl('stack_b', .092, .078, blue, (1.06, -.15, .034)),
              bowl('stack_c', .088, .030, blue, (1.06, -.15, .078)),
              K.move(K.revolve('plate', [(0, 0), (.07, 0), (.105, .014), (.104, .017), (.068, .004), (0, .004)], white, 48), (1.36, -.17, 0)),
              bowl('black_bowl', .085, .055, black, (1.36, -.17, .0052)),
              bowl('stack_d', .072, .055, blue, (1.36, -.17, .034))]
    return parts


@K.model
def cast_skillet(r=.1295, height=.068, handle=.189, n=64):
    """Black cast frying pan, 26 cm, its rim 7 mm wide; the handle along +x rises to its end."""
    black = K.material('dark_kitchen_skillet', (.030, .030, .032), .35)
    out = [(0, 0), (.060, 0), (r-.036, 0), (r-.029, .003), (r-.012, height*.55), (r-.0015, height-.008), (r, height-.004),
           (r, height-.0015), (r-.0015, height)]
    inn = [(r-.0055, height), (r-.0070, height-.0015), (r-.0085, height-.008), (r-.019, height*.55), (r-.036, .0085),
           (r-.043, .0062), (.060, .006), (0, .006)]
    pan = K.revolve('skillet', out+inn, black, n)
    path = K.smooth([(r-.006, 0, height-.018), (r+.035, 0, height-.013), (r+.09, 0, height+.003), (r+.14, 0, height+.014), (r+handle, 0, height+.017)], 5)
    return [K.join(pan, K.sweep('skillet_grip', path, [(.0065*x, .0135*y) for x, y in K.circle(1., 16)], black, (0, 0, 1)))]


@K.model
def steel_knob_lid(r=.1240, tall=.0490, cap=.0225, glass_top=.0180, n=48):
    """Domed glass lid, 25 cm, with a flat steel band, a steel cone and a black cap of 2*cap on it. z = 0 is the lower face of the band. A shiny solid dome, as our pictures know no glass."""
    glass, band = K.material('dark_kitchen_glass', (.27, .285, .285), .06), K.material('dark_kitchen_band', (.72, .72, .71), .18, .95)
    black = K.material('dark_kitchen_knob_black', (.045, .045, .052), .45)
    steel = K.material('dark_kitchen_steel', (.66, .66, .65), .28, .9)
    a, t, z = r-.0040, .0040, glass_top

    def h(q):
        return .0048+(z-.0048)*(1-(q/a)**2)
    line = [(0, h(0)-t), *((q, h(q)-t) for q in np.linspace(.012, a-.012, 9)), (a-.0040, 0), (r-.0008, 0), (r, .0008),
            (r, .0040), (r-.0010, .0048), *((q, h(q)) for q in np.linspace(a, .012, 11)), (0, h(0))]
    lid = K.revolve('lid', line, glass, n)
    K.paint(lid, band, lambda c, _: (c.x**2+c.y**2)**.5 > a-.0045)
    k = [(0, z-.0025), (.0325, z-.0025), (.0345, z-.0005), (.0335, z+.0015), (.0250, z+.0060), (.0215, z+.0095)]
    k += [(cap-.0010, z+.0100),
          (cap, z+.0110)]+[(cap, q) for q in np.linspace(z+.0145, tall-.0035, 4)]+[(cap-.0010, tall-.0010),
          (cap-.0035, tall), (.0100, tall), (0, tall)]
    head = K.revolve('knob', k, black, 48)
    K.paint(head, steel, lambda c, n: c.z < z+.0095)
    lid = K.join(lid, head)
    lid.name = 'lid'
    return [lid]


@K.model
def tea_bottle(half=.0315, height=.212, cap=.0200):
    """Square plastic bottle of iced tea, full, with a round neck, a black cap of 2*cap and a black label with a yellow stripe and a green leaf."""
    tea, clear, black, label, yellow, green = K.material('dark_kitchen_tea', (.15, .050, .018), .10), K.material('dark_kitchen_tea_foam', (.62, .50, .40), .2), K.material('dark_kitchen_knob_black', (.045, .045, .052), .45), K.material('dark_kitchen_tea_label', (.030, .032, .030), .5), K.material('dark_kitchen_tea_yellow', (.80, .70, .25), .5), K.material('dark_kitchen_tea_green', (.10, .42, .22), .5)

    def ring(z, a, p):
        return [(x, y, z) for x, y in K.oval(0, 0, a, a, a, p, 48)]
    z = height-.0215                                         # lower edge of the cap
    body = K.loft('bottle', [ring(0, half*.90, 5.), ring(.004, half, 5.), ring(.020, half, 5.), ring(.055, half*.985, 5.), ring(.090, half*.985, 5.), ring(.122, half, 5.), ring(.132, half*.96, 4.), ring(.145, half*.74, 3.), ring(.160, .0175, 2.4), ring(.172, .0160, 2.), ring(z-.0003, .0160, 2.)], tea)
    K.paint(body, clear, lambda c, n: c.z > .160)
    K.paint(body, label, lambda c, n: .021 < c.z < .121)
    top = K.revolve('cap', [(0, z), (cap-.0008, z), (cap, z+.0010), (cap, z+.0055), (cap, z+.0100), (cap, z+.0145), (cap, z+.0180), (cap-.0004, height-.0020), (cap-.0014, height-.0008), (cap-.0032, height), (.0090, height), (0, height)], black, 48)
    parts = [K.join(body, top)]
    for i in range(4):
        b, t = half*.985, []
        t.append(K.box(f'stripe_{i}', (-.022, -b-.0004, .108), (.022, -b+.0012, .118), yellow, .0002, 1))
        t += [K.box(f'word_{i}_{k}', (-.016, -b-.0004, y), (.016, -b+.0012, y+.007), K.material('dark_kitchen_foil_white', (.88, .88, .86), .3), .0002, 1) for k, y in enumerate((.094, .083))]
        t += [K.move(K.box(f'leaf_{i}_{k}', (-.005, -b-.0004, -.011), (.005, -b+.0012, .011), green, .0002, 1), (.009*k, 0, .060), rot=(0, 35*k, 0)) for k in (-1, 1)]
        parts += [K.move(p, (0, 0, 0), rot=(0, 0, 90*i)) for p in t]
    return parts


@K.model
def big_bowl(r=.1425, wall=.0044, deep=(.085, .130, .165), pale=(.36, .56, .62)):
    """Big deep bowl of hard plastic, 28.5 cm wide and 12.8 cm high: dark slate blue outside, paler inside. Profile read off both room cameras; the wall by the closed jaws (4.9 mm with the bend of the wall)."""
    out = K.material('dark_kitchen_bowl_out', deep, .28)
    inn = K.material('dark_kitchen_bowl_in', tuple(.45*a+.55*b for a, b in zip(deep, pale)), .32)
    rim = K.material('dark_kitchen_bowl_rim', pale, .35)
    q = np.array(K.smooth([(.0650, .0035, 0), (.0775, .0140, 0), (.0940, .0290, 0), (.1090, .0460, 0), (.1230, .0650, 0),
                           (.1330, .0840, 0), (.1385, .1000, 0), (.1410, .1140, 0), (r, .1270, 0)], 3))[:, :2]
    k = [0]                                              # rings every 5 mm where jaws grip, every 2 cm below: 20000 triangles took minutes to check
    for i in range(1, len(q)):
        if i == len(q)-1 or np.hypot(*(q[i]-q[k[-1]])) > (.0045 if q[i, 1] > .100 else .0190):
            k.append(i)
    q = q[k]
    d = np.gradient(q, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)/np.hypot(*d.T)[:, None]
    line = [(0, .0030), (.0560, .0030), (.0580, 0), (.0625, 0)]+[tuple(p) for p in q]+[(r-.0010, .1280)]
    t = np.interp(q[:, 1], (.075, .098), (.0030, wall))[:, None]      # thinner below the grip: only so the glass lid lies as deep in it as filmed
    back = [(r-wall+.0010, .1280)]+[tuple(p) for p in (q+n*t)[::-1]]+[(.0520, .0065), (0, .0060)]
    bowl = K.revolve('bowl', line+back, out, 96)
    K.paint(bowl, inn, lambda c, m: c.z > .0045 and (c.x*m.x+c.y*m.y < 0 or m.z > .7))
    K.paint(bowl, rim, lambda c, m: c.z > .1262)
    return [bowl]


@K.model
def small_snack_bag(size=(.112, .082, .026), main=(.05, .30, .14), spot=(.80, .62, .30)):
    """Small shiny bag of sweets, a stiff pillow with crimped ends; lies on z = 0, its long side along x."""
    foil, print_ = K.material('dark_kitchen_foil', main, .22, .25), K.material('dark_kitchen_foil_spot', spot, .3)
    white = K.material('dark_kitchen_foil_white', (.88, .88, .86), .3)
    a, b, h = size[0]/2, size[1]/2, size[2]/2
    loops = []
    for u in np.linspace(-1, 1, 17):
        fat = max((1-abs(u)**3)**.8, .06)
        w = b*(1-.10*(1-abs(u)**4))
        loops.append([(a*u, w*c, h+h*fat*(1 if t > 0 else -1)*abs(t)**.9) for c, t in K.circle(1., 24)])
    bag = K.loft('bag', loops, foil)
    K.paint(bag, print_, lambda c, m: m.z > .3 and (c.x/a/.62)**2+((c.y+.1*b)/b/.52)**2 < 1)
    K.paint(bag, white, lambda c, m: abs(c.x) > a*.95 or (m.z > .3 and .60*b < c.y < .78*b and abs(c.x) < .55*a))
    return [bag]


@K.model
def dark_spray_can(r=.0265, height=.205, body=(.70, .70, .68), band=(.16, .16, .15), lying=False):
    """Aerosol can of cooking oil with a cap, standing on z = 0, or lying there with its foot at y = 0 and its cap towards +y."""
    tin, print_ = K.material('dark_kitchen_can', body, .3, .3), K.material('dark_kitchen_can_band', band, .4)
    cap, foot = K.material('dark_kitchen_can_cap', (.80, .80, .78), .4), K.material('dark_kitchen_can_foot', (.60, .60, .60), .25, .9)
    can = K.revolve('can', [(0, .004), (r*.80, .004), (r*.92, 0), (r, .003), (r, .003+.001), (r, height*.35),
                            (r, height*.36), (r, height*.52), (r, height*.53), (r, height*.72), (r*.78, height*.80),
                            (r*.70, height*.81), (r*.70, height-.002), (r*.66, height), (0, height)], tin, 40)
    K.paint(can, print_, lambda c, m: height*.355 < c.z < height*.525)
    K.paint(can, cap, lambda c, m: c.z > height*.803)
    K.paint(can, foot, lambda c, m: c.z < .0045)
    return [K.move(can, (0, 0, r), rot=(-90, 0, 0)) if lying else can]


@K.model
def round_flat_lid(r=.112, height=.012, wall=.0022, edge=.0055, n=40):
    """Round lid of milky plastic with a pale blue rim, lying on its rim."""
    milk, blue = K.material('dark_kitchen_lid_milk', (.80, .84, .83), .3), K.material('dark_kitchen_lid_blue', (.42, .64, .69), .4)
    lid = K.revolve('flat_lid', [(0, height-.0055), (r-.020, height-.0055), (r-.018, height-.001), (r-.010, height-.0008),
                                 (r-.009, height), (r-.0015, height), (r, height-.0015), (r, .0008), (r-.0008, 0),
                                 (r-edge+.0006, 0), (r-edge, .0008), (r-edge, height-.0032), (r-.0185, height-.0034),
                                 (r-.0205, height-.0055-wall), (0, height-.0055-wall)], milk, n)
    K.paint(lid, blue, lambda c, _: (c.x**2+c.y**2)**.5 > r-.0165)
    return [lid]
