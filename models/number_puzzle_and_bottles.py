"""Things. Number board: RH20T task_0111_user_0010_scene_0001_cfg_0001 (Fang et al. 2023, rh20t.github.io, scenes 1 to 5 CC BY-SA 4.0); only measures are in here, no pictures.
Outlines are clicked in the first wrist picture (straight down, focal length 458 pixels), x and y in its pixels."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T

FACE, SURFACE = .949e-3, .968e-3                          # metres a pixel at the pieces' tops and at the board's surface
THICK, BOARD, FLOOR, PLAY = .0150, .0090, .0025, .0010    # pieces, board, floor of its holes; room all round a piece in its hole
CORNER = (388.0, 187.8)                                   # the board's corner beside the 1


def _uv(p, scale):
    """Pixels to the board's frame: origin at the corner beside the 1, x along the digits towards 10, y from the front edge to the pegs."""
    p = np.asarray(p, float)
    return np.c_[(CORNER[0]-320)*SURFACE-(p[:, 0]-320)*scale, (p[:, 1]-180)*scale-(CORNER[1]-180)*SURFACE]


def _a(p):                                               # clicked in the 10-fold picture of the right end
    return np.asarray(p, float)/10+[290, 110]


def _b(p):                                               # clicked in the 4-fold picture of the whole board
    return np.asarray(p, float)/4+[0, 105]


def _ccw(p):
    p = [tuple(map(float, q)) for q in p]
    a = sum(x0*y1-x1*y0 for (x0, y0), (x1, y1) in zip(p, p[1:]+p[:1]))
    return p if a > 0 else p[::-1]


def _round(p, n=4):
    return _ccw([(q[0], q[1]) for q in K.smooth([(x, y, 0) for x, y in p], n, True)])


def _grow(p, d, step=.0012):
    """An outline moved outwards by d (small against its bends), points every `step`."""
    p = np.array(K.subdivide(_ccw(p), step))
    t = np.roll(p, -1, 0)-np.roll(p, 1, 0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return [tuple(q) for q in p+d*np.c_[t[:, 1], -t[:, 0]]]


ONE = [(185, 145), (187, 115), (207, 90), (250, 79), (292, 90), (311, 118), (318, 160), (321, 250), (324, 325), (338, 352),
       (372, 370), (425, 375), (450, 390), (457, 422), (450, 450), (425, 470), (380, 482), (345, 500), (320, 535),
       (302, 568), (280, 586), (252, 590), (225, 582), (208, 560), (203, 500), (194, 320)]
BLUE = [(1060, 605), (1100, 555), (1150, 542), (1290, 635), (1435, 735), (1395, 805), (1340, 795), (1290, 750), (1225, 845),
        (1165, 935), (1232, 985), (1205, 1045), (1100, 1040), (1030, 1005), (985, 965), (1062, 820), (1140, 665)]
TWO = [(250, 880), (270, 855), (310, 848), (450, 848), (590, 848), (630, 862), (642, 895), (635, 930), (600, 985),
       (540, 1040), (480, 1090), (430, 1130), (405, 1180), (410, 1225), (440, 1245), (480, 1235), (505, 1200), (522, 1160),
       (560, 1143),
       (610, 1160), (636, 1200), (630, 1250), (595, 1310), (530, 1350), (450, 1365), (370, 1355), (300, 1310), (265, 1250),
       (255, 1190), (275, 1120), (330, 1060), (390, 1010), (430, 983), (380, 974), (290, 972), (258, 945)]
MOON = [(682, 1455), (760, 1475), (840, 1525), (900, 1600), (930, 1690), (920, 1790), (870, 1880), (790, 1925), (712, 1945),
        (702, 1850), (695, 1700), (685, 1560)]
DIGITS = {
    '3': ([(1100, 395), (1120, 370), (1160, 357), (1210, 362), (1240, 385), (1250, 410), (1240, 433), (1215, 437), (1195, 415), (1180, 402), (1162, 407), (1160, 428), (1175, 445), (1190, 465), (1180, 485), (1160, 495), (1157, 513),
           (1170, 525), (1188, 515), (1205, 492), (1235, 492), (1248, 515), (1240, 550), (1205, 568), (1160, 568),
           (1120, 550), (1100, 515), (1105, 485), (1118, 465), (1103, 440)], [], (.93, .55, .16)),
    '4': ([(940, 390), (950, 365), (970, 357), (990, 368), (1000, 398), (1062, 402), (1082, 418), (1080, 440), (1050, 490), (1015, 535), (985, 562), (960, 563), (942, 540), (938, 455), (917, 440), (917, 408)], [((1000, 468), 19)], (.20, .14, .12)),
    '5': ([(748, 440), (752, 395), (785, 365), (835, 357), (885, 368), (902, 395), (885, 415), (850, 412), (828, 402), (808, 418), (808, 440), (830, 450), (870, 442), (892, 460), (893, 520), (890, 560), (875, 571), (820, 571), (770, 571),
           (755, 555), (759, 528), (780, 518), (835, 516), (838, 497), (790, 492), (760, 470)], [], (.80, .37, .47)),
    '6': ([(565, 430), (580, 385), (620, 362), (670, 365), (710, 395), (725, 440), (722, 500), (700, 545), (660, 565), (610, 565), (580, 545), (585, 520), (620, 513), (655, 513), (660, 494), (610, 488), (575, 465)], [((640, 430), 25)], (.10, .67, .70)),
    '7': ([(400, 562), (404, 542), (430, 500), (455, 440), (468, 385), (485, 362), (510, 365), (522, 385), (515, 430), (495, 490), (485, 518), (540, 521), (556, 540), (545, 566), (470, 571)], [], (.07, .32, .33)),
    '8': ([(235, 420), (255, 375), (300, 358), (350, 362), (383, 393), (388, 430), (374, 462), (385, 490), (380, 530), (345, 562), (295, 568), (250, 550), (232, 515), (240, 482), (252, 460)], [((307, 427), 26), ((305, 508), 23)], (.72, .33, .42)),
    '9': ([(62, 440), (80, 390), (120, 362), (170, 362), (205, 385), (200, 415), (165, 414), (130, 406), (114, 422), (128, 438), (180, 430), (210, 455), (220, 500), (205, 545), (165, 568), (115, 566), (78, 535), (62, 490)], [((140, 500), 26)], (.38, .45, .72)),
    '10': ([(20, 365), (20, 440), (22, 500), (52, 505), (50, 530), (20, 540), (5, 566), (-25, 566), (-28, 520), (-60, 558), (-110, 566), (-150, 530), (-160, 460), (-150, 400), (-110, 362), (-60, 366), (-28, 400), (-22, 366)], [((-92, 463), 30)], (.10, .42, .45)),
}
SHAPES = {
    'oval': ([(1348+66*cos(a), 700+100*sin(a)) for a in np.arange(24)*pi/12], (.40, .58, .68)),
    'square': ([(1144, 613), (1200, 613), (1256, 613), (1256, 700), (1256, 790), (1200, 790), (1144, 790), (1144, 700)], (.93, .55, .16)),
    'star': ([(968, 620), (1020, 640), (1080, 618), (1085, 675), (1120, 715), (1068, 735), (1035, 790), (1000, 742), (938, 735), (975, 690)], (.20, .14, .12)),
    'heart': ([(850, 634), (890, 616), (925, 640), (928, 690), (890, 745), (845, 780), (795, 745), (755, 690), (755, 640), (800, 618)], (.80, .37, .47)),
    'octagon': ([(640+84*cos(a+pi/8), 700+84*sin(a+pi/8)) for a in np.arange(8)*pi/4], (.10, .67, .70)),
    'rect': ([(372, 634), (445, 634), (518, 634), (518, 708), (518, 780), (445, 780), (372, 780), (372, 708)], (.07, .32, .33)),
    'circle': ([(262+76*cos(a), 700+80*sin(a)) for a in np.arange(24)*pi/12], (.72, .30, .36)),
    'slant': ([(-50, 628), (30, 628), (112, 628), (132, 700), (152, 772), (70, 772), (-15, 772), (-35, 700)], (.38, .50, .62)),
    'kite': ([(-240, 640), (-150, 640), (-120, 772), (-195, 790), (-275, 772)], (.10, .42, .45)),
}
YELLOW = (.86, .83, .55)


def _wood(name, rgb, rough=.55):
    return K.material(name, rgb, rough)


HOLE = _uv([(370.15, 220.05)], SURFACE)[0]                 # middle of the hole of the 1 on the board


def one_outline(grow=0., at=(0., 0.)):
    """The 1 about its middle, turned as its hole (as clicked it lay 2.4 degrees askew)."""
    a, p = np.radians(-2.4), _uv(_a(ONE), FACE)
    p = p @ np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])
    p = np.array(_round(p, 3))
    p = p-(p.min(0)+p.max(0))/2+at
    return _grow(p, grow) if grow else [tuple(q) for q in p]


@K.model
def number_one():
    """The light yellow 1: 11.7 wide in the stem, 48 long, 15 thick. Origin in the middle of its underside; unturned it lies as in its hole."""
    return [K.extrude('one', K.subdivide(one_outline(), .004), 0, THICK, _wood('number_yellow', YELLOW), .0008, 2)]


@K.model
def blue_digit():
    """Another 1, light blue, with a foot: from another set, it fits nowhere."""
    p = _uv(_a(BLUE), FACE)
    c = p.mean(0)
    return [K.extrude('blue', _ccw(K.subdivide([(x-c[0], y-c[1]) for x, y in p], .006)), 0, THICK, _wood('blue_digit', (.38, .66, .78)), .0010, 2)]



@K.model
def number_board(size=(.4400, .1350)):
    """Number board of birch: ten columns, a row of digits along its front edge, a row of shapes, a row of pegs of growing length. The hole of the 1 is empty: its walls stand 1.1 from the piece all round, its floor is a white
    printed sheet. The other pieces sit in their holes and are one with the board here (in reality loose, with the same play)."""
    birch, sheet, ink = _wood('number_birch', (.86, .78, .62), .5), _wood('number_sheet', (.90, .93, .95), .6), _wood('number_ink', (.30, .22, .30), .7)
    top = K.extrude('board', K.subdivide(K.rounded_rect((0, 0), size, .009, 6), .03), FLOOR, BOARD, birch, .0010, 2)
    hole = one_outline(PLAY, HOLE)
    K.cut(top, K.extrude('hole', hole, 0, .02, birch))
    K.cut(top, K.loft('rim', [[(x, y, z) for x, y in one_outline(PLAY+d, HOLE)] for d, z in ((0., BOARD-.0006), (.0012, BOARD+.0006))], birch))
    parts = [top, K.extrude('sheet', K.rounded_rect((.0003, .0003), (size[0]-.0003, size[1]-.0003), .009, 6), 0, FLOOR, sheet)]
    c = HOLE
    for i, y in enumerate((-.014, -.006, .003, .011)):   # the print on the hole's floor
        parts.append(K.box(f'mark_{i}', (c[0]+.003, c[1]+y, FLOOR-.0002), (c[0]+.0045, c[1]+y+.0014, FLOOR+.00005), ink))
    def piece(name, p, rgb, holes=(), smooth=3):
        o = _round(p, smooth) if smooth else _ccw(p)
        ob = K.extrude('p_'+name, o, FLOOR+.001, FLOOR+THICK, _wood('number_'+name, rgb))
        for (x, y), r in holes:
            (u, v), = _uv(_b([(x, y)]), FACE)
            K.cut(ob, K.extrude('eye', [(u+r/4*FACE*q, v+r/4*FACE*w) for q, w in K.circle(1., 16)], 0, .03, _wood('number_'+name, rgb)))
        K.bevel(ob, .0008, 1)
        parts.append(ob)
    piece('two', _uv(_a(TWO), FACE), (.40, .58, .68))
    piece('moon', _uv(_a(MOON), FACE), YELLOW, smooth=0)
    for n, (p, holes, rgb) in DIGITS.items():
        piece(n, _uv(_b(p), FACE), rgb, holes, 2)
    for n, (p, rgb) in SHAPES.items():
        piece(n, _uv(_b(p), FACE), rgb, smooth=0 if n in ('octagon', 'rect', 'square', 'slant', 'kite', 'oval', 'circle') else 2)
    for i in range(10):
        parts.append(K.move(K.revolve(f'peg_{i}', [(0, BOARD-.004), (.0048, BOARD-.004), (.0048, BOARD+.008),
                (.0048, BOARD+.0135+.0046*i), (.0040, BOARD+.0145+.0046*i),
                (0, BOARD+.0145+.0046*i)], birch, 20), (.022+.0428*i, .121, 0)))
    return parts


def _rosewood(path):
    """Glossy red-brown laminate, dark streaks along v."""
    n = 1024
    a, b, c = T._noise(n, n, (90, 3), 41), T._noise(n, n, (30, 2), 42), T._noise(n, n, (400, 9), 43)
    t = np.clip(1.6*(.5*a+.35*b+.25*c)-.45, 0, 1)
    return T._save(path, T._mix([.17, .065, .03], [.56, .27, .12], t))


@K.model
def number_table(near=.13, far=.737, half=.75, thick=.016, ground=-.80):
    """Glossy red-brown board on the robot's metal bench. Top at z = 0, x from the robot, as in the film from 13 to 74 cm in front of it."""
    wood = K.material('number_table', rough=.13, image=_rosewood(K.TEX/'number_table.jpg'))
    alu, leg = K.material('number_alu', (.70, .71, .73), .35, .7), K.material('number_leg', (.60, .61, .62), .4, .6)
    parts = [K.box_uv(K.box('top', (near, -half, -thick+.0001), (far, half, 0), wood, .0015, 2), .8),
             K.box('bench', (-.40, -half-.05, -thick-.06), (1.10, half+.05, -thick), alu, .002, 1)]
    parts += [K.box(f'leg_{i}', (a-.04, b-.04, ground), (a+.04, b+.04, -thick-.0601),
                    leg) for i, (a, b) in enumerate(((-.33, -half), (1.03, -half), (-.33, half), (1.03, half)))]
    return K.cut_up(parts)


# four bottles and a small black refrigerator: HiFi-UMI-2K put_the_drinks_into_the_refrigerator__0258_551 (CC BY 4.0). Places and widths from the recorded glove, the rest from its two films
BOTTLES = dict(                                          # radius, height, radius of the neck under its ring, radius and height of the cap, where the shoulder begins, colours of liquid, label and cap
    tea=(.0330, .205, .0180, .0200, .0165, .128, (.70, .68, .58), (.88, .86, .78), (.90, .90, .88)),
    blue=(.0335, .228, .0180, .0200, .0165, .150, (.05, .19, .62), (.12, .30, .75), (.05, .12, .72)),
    cola=(.0300, .176, .0132, .0145, .0145, .098, (.075, .022, .015), (.74, .05, .05), (.80, .06, .05)),
    water=(.0320, .235, .0132, .0145, .0145, .150, (.80, .84, .85), (.74, .08, .08), (.82, .07, .06)),
)


@K.model
def fridge_bottle(kind='tea'):
    """A closed drinking bottle, standing on z = 0: straight body with a label, shoulder, 19 mm of straight neck below the ring, screw cap."""
    r, h, n, c, ch, s, liquid, label, cap = BOTTLES[kind]
    z = h-ch-.0025                                       # underside of the ring under the cap
    lo = z-.019
    body = [(0, .0022), (r-.012, .0022), (r-.008, 0), (r-.003, .0015), (r, .006), (r, .020), (r, .040), (r, .060),
            (r, .080), (r, s), ((r*.88+n*.12), s+.30*(lo-s)), ((r+n)/2, s+.62*(lo-s)), (n+.0015, lo-.002), (n, lo+.001),
            (n, z-.009), (n, z-.0005),
            (n+.0028, z), (n+.0028, z+.0020), (n-.001, z+.0022), (0, z+.0022)]
    parts = [K.revolve('bottle', body, K.material(f'furniture_{kind}', liquid, .16), 40)]
    a, b = .030, min(s-.004, .118)
    parts.append(K.revolve('label', [(r-.001, a), (r+.0003, a), (r+.0003, (a+b)/2), (r+.0003, b), (r-.001, b)],
                           K.material(f'furniture_{kind}_label', label, .4), 40))
    if kind in ('water', 'tea'):
        parts.append(K.revolve('band', [(r-.0005, .070), (r+.0006, .070), (r+.0006, .100), (r-.0005, .100)],
                               K.material('furniture_band', (.93, .92, .90) if kind == 'water' else (.62, .10, .08), .4),
                               40))
    parts.append(K.revolve('cap', [(0, z+.0024), (c, z+.0024), (c, h-.0012), (c-.0012, h), (0, h)], K.material(f'furniture_{kind}_cap', cap, .4), 32))
    return parts


FRIDGE = dict(wide=.380, deep=.430, high=.500, inner=.320, floor=.130, ceiling=.452, back=.330)


@K.model
def small_fridge(open_=235.):
    """Small black bar refrigerator, its door swung right round to its side: one compartment 32 wide, 32 high, 33 deep over the step of the compressor; three ribs below. Origin on the ground below the middle of its front, the back towards +y."""
    f = FRIDGE
    w, i = f['wide']/2, f['inner']/2
    black, liner = K.material('furniture_black', (.030, .031, .034), .32), K.material('furniture_liner', (.060, .062, .068), .45)
    seal = K.material('furniture_seal', (.10, .10, .105), .7)
    body = K.box('body', (-w, 0, .015), (w, f['deep'], f['high']), black, .006, 3)
    K.cut(body, K.box('cave', (-i-.003, -.05, f['floor']-.003), (i+.003, f['back']+.003, f['ceiling']+.003), black))
    lin = K.box('liner', (-i-.003, .0005, f['floor']-.003), (i+.003, f['back']+.003, f['ceiling']+.003), liner)
    hole = K.extrude('room', K.rounded_rect((-i, f['floor']), (i, f['ceiling']), .008, 4), -.05, f['back'], liner, axes='xzy')
    K.cut(lin, hole)
    parts = [body, lin]
    for k, z in enumerate((.040, .066, .092)):
        parts.append(K.box(f'rib_{k}', (-i, -.004, z), (i, .0005, z+.010), liner, .0015, 1))
    door = K.box('door', (-f['wide'], -.052, .015), (-.004, -.012, f['high']), black, .010, 4)
    K.join(door, K.box('door_seal', (-f['wide']+.018, -.0125, .035), (-.020, -.004, f['high']-.018), seal, .002, 1))
    K.join(door, K.box('door_panel', (-f['wide']+.045, -.0045, .060), (-.045, .014, f['high']-.045), liner, .006, 2))
    parts.append(K.move(door, (w+.050, 0, 0), (0, 0, open_)))
    parts += [K.box('hinge', (w-.050, -.004, f["high"]+.0002), (w+.050, .024, f['high']+.006), black, .002, 1)]
    return parts+[K.move(K.revolve(f'foot_{k}', [(0, 0), (.014, 0), (.014, .0152), (0, .0152)], seal, 20),
                         (x, y, 0)) for k, (x, y) in enumerate(((-w+.03, .03), (w-.03, .03), (-w+.03, f['deep']-.03), (w-.03, f['deep']-.03)))]


@K.model
def fridge_room(x0=-.75, x1=2.2, y0=-2.6, y1=.58, h=2.2):
    """White hut with a grey concrete floor (z = 0); the refrigerator stands before its back wall."""
    from models.room import ceiling, lamps
    wall, floor = K.material('furniture_wall', (.80, .81, .82), .85), K.material('furniture_floor', rough=.5, image=T.concrete(K.TEX/'concrete.jpg'))
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, -.1), (x1+.2, y1+.2, 0), floor), 2.4),
             K.box('wall_0', (x0-.2, y0, 0), (x0, y1, h), wall), K.box('wall_1', (x1, y0, 0), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, 0), (x1+.2, y0, h), wall), K.box('wall_3', (x0-.2, y1, 0), (x1+.2, y1+.2, h), wall)]
    return K.cut_up(parts)+[ceiling(x0, x1, y0, y1, h)]+lamps([(.3, -.6), (1.4, -1.6)], h)


# hex key set: Neocambrian-UMI-1000 episode 23888 (CC BY-NC 4.0, non-commercial; only measures are in here). Taparia KM-9V, keys as in ISO 2936
KEYS = {1.5: (45, 14), 2: (50, 16), 2.5: (56, 18), 3: (63, 20), 4: (70, 25), 5: (80, 28), 6: (90, 32), 8: (100, 36), 10: (112, 40)}   # long and short arm over all
CASE = dict(wide=.075, long=.130, high=.0100, wall=.0016, floor=.0016, rib=.0011, play=.0004)
RIBS = [.0046, .0046, .0046, .0046, .0046, .0048, .0052, .0070, .0085, .0085]   # heights over the floor, from the smallest slot's outer side to the largest one's


def key_places():
    """For each size the place of the key's bend (where the middles of its arms meet) in the case: x from the hinge edge to the left (negative), y from the middle to the tips; and the middles of the ten ribs."""
    c, x, y, out, ribs = CASE, -.0046, -.052, {}, [-.0046]
    for s in sorted(KEYS, reverse=True):
        w = s*1e-3+c['play']
        out[s] = (x-c['rib']/2-w/2, y+s*.5e-3)
        x -= w+c['rib']
        y += s*1e-3+.0015
        ribs.append(x)
    return out, ribs[::-1]


@K.model
def case_hex_key(size=5):
    """Hex key, lying as in its slot: a ridge below at z = 0, long arm along +y, short arm along -x, origin where their middles meet."""
    s, (a, b) = size*1e-3, KEYS[size]
    a, b, r, c = a*1e-3-s/2, b*1e-3-s/2, 1.5*s, s/2/cos(pi/6)
    turn = [(-r+r*cos(t), r-r*sin(t), c) for t in np.linspace(0, pi/2, 9)]
    path = [(0, a, c), (0, (a+r)/2, c)]+turn+[(-(b+r)/2, 0, c), (-b, 0, c)]
    return [K.sweep('key', path, [(c*cos(k*pi/3), c*sin(k*pi/3)) for k in range(6)], K.material('lock_steel', (.035, .035, .038), .32, .5), up=(0, 0, 1))]


@K.model
def green_case():
    """Green plastic case, laid open: a tray with two combs of upright ribs that hold nine hex keys side by side, and its lid at the right (+x) on a hinge: 0 open and flat on the table, 180 degrees shut. Origin on the table below the middle of the hinge edge of the tray."""
    c, g = CASE, K.material('lock_green', (.02, .56, .46), .38)
    parts = []
    for n, x0, x1 in (('tray', -c['wide'], 0.), ('lid', .0016, .0016+c['wide'])):
        box = K.extrude(n, K.rounded_rect((x0, -c['long']/2), (x1, c['long']/2), .006, 5), 0, c['high'], g)
        K.cut(box, K.extrude('in',
                             K.rounded_rect((x0+c['wall'], -c['long']/2+c['wall']), (x1-c['wall'], c['long']/2-c['wall']), .0046, 5),
                             c['floor'], .05, g))
        parts.append(box)
    lid = [parts.pop()]
    parts.append(K.box('hinge', (-.0004, -.058, c['high']-.0014), (.0020, .058, c['high']-.0008), g))
    places, ribs = key_places()
    f, sizes = c['floor']-.0003, sorted(KEYS)
    for i, x in enumerate(ribs):
        u = i/9
        lo, hi = .0126-u*.0128, .0270+u*.0110                      # the comb in the middle: 14 long at the smallest key, 38 at the largest
        parts.append(K.box(f'rib_{i}', (x-c['rib']/2, lo, f), (x+c['rib']/2, hi, c['floor']+RIBS[i]), g, .0003, 1))
    for i, s in enumerate(sizes):
        x, y = places[s]
        end, m = x-(KEYS[s][1]-s/2)*1e-3, .006+.0008*i
        parts.append(K.box(f'comb_{i}', (end+.0010, y-s*.5e-3-.0013, f), (end+.0010+m, y-s*.5e-3-.0002, c['floor']+RIBS[i+1]-.0005), g, .0002, 1))
        if s < 4:
            for j, v in enumerate((.0154, .0233)):              # small keys lie on little bars, so that all are about as high
                parts.append(K.box(f'bar_{i}_{j}', (x-(s*1e-3+c['play'])/2-.0002, v-.0006, f),
                                   (x+(s*1e-3+c['play'])/2+.0002, v+.0006, c['floor']+.0046-s*1.155e-3), g))
    for n, a, b in (('a', (.012, .034), (.066, .041)), ('b', (.016, -.045), (.050, .004))):   # two low ribs in the lid
        d = np.array(b)-a
        lid.append(K.move(K.box('lid_rib_'+n, (0, -.0006, f), (float(np.hypot(*d)), .0006, .0060), g), (*a, 0),
                          (0, 0, float(np.degrees(np.arctan2(d[1], d[0]))))))
    lid = K.group('lid', lid)
    for v in lid.data.vertices:                             # about its hinge
        v.co.x -= .0008
        v.co.z -= c['high']
    lid.location = .0008, 0, c['high']
    return parts+[lid], dict(lid=dict(joint='hinge', axis=[0., -1., 0.], limits=[0., pi], q0=0.))


@K.model
def dark_table(x0=-.62, x1=.62, y0=-.42, y1=.30, thick=.025, ground=-.74, walnut=False):
    """Dark laminate or walnut tabletop at z = 0."""
    top, leg = K.material('lock_top', (.10, .103, .11), .45), K.material('lock_leg', (.25, .25, .26), .4, .5)
    if walnut:
        grain = T.grain(K.TEX/'pouch_walnut.jpg', (.25, .15, .105), (.49, .36, .27),
                        [(.65, (96, 3), 4), (.35, (14, 2), 4)], n=768)
        top = K.material('pouch_walnut', rough=.43, image=grain)
    parts = [K.box('top', (x0, y0, -thick), (x1, y1, 0), top, .002, 2)]
    if walnut:
        K.box_uv(parts[0], .65)
    parts += [K.box(f'leg_{i}', (x-.02, y-.02, ground), (x+.02, y+.02, -thick-.0001),
                    leg) for i, (x, y) in enumerate(((x0+.05, y0+.05), (x1-.05, y0+.05), (x0+.05, y1-.05), (x1-.05, y1-.05)))]
    return K.cut_up(parts)


@K.model
def bobbin_bench():
    """Light laminate desk (top at z = 0) before a wall; a flat bed extension of the sewing machine lies in front."""
    m, wall = K.material('cycle_desk', (.62, .60, .57), .5), K.material('cycle_wall', (.72, .74, .76), .85)
    ivory = K.material('cycle_ivory', (.86, .86, .84), .4)
    return K.cut_up([K.box('desk', (-.60, -.30, -.032), (.60, .40, 0), m, .003, 2), K.box('wall', (-1.6, .41, -.75), (1.6, .44, 1.6), wall),
                   K.box('column', (.0815, -.024, .0001), (.175, .135, .30), ivory, .012, 3),
                   K.box('arm', (-.16, .022, .195), (.175, .135, .30), ivory, .012, 3)])


@K.model
def bobbin_lamps():
    from models.room import lamps
    return lamps([(-.55, -.65), (.55, -.65)], 1.55)


def _power_ring(d, z, k=1.):
    """Outline of the small video plug (13.9 x 4.45 mm, two corners cut), grown by d mm, at height z (mm)."""
    a, b, c, m = 6.95+d, 2.225+d, 5.45+d*.6, -.725-d*.4
    return [(x/1000, y/1000, z/1000) for x, y in ((-c, -b), (c, -b), (a, m), (a, b), (-a, b), (-a, m))]


@K.model
def video_plug():
    """White video plug. Middle of the gold mouth in the origin, lead up (+z), cut corners towards -y, logo on the broad side (+y)."""
    white, gold = K.material('power_pvc', (.93, .93, .90), .42), K.material('power_gold', (.86, .69, .31), .27, .8)
    grey = K.material('power_logo', (.30, .31, .33), .5)
    shell = K.loft('shell', [_power_ring(-.25, 0), _power_ring(-.08, .35), _power_ring(0, .9), _power_ring(0, 11.4)], gold)
    K.cut(shell, K.loft('mouth', [_power_ring(-1., -1), _power_ring(-1., 10.5)], gold))      # the shell is .4 mm of sheet with plastic inside: one wall here
    parts = [shell, K.box('grip', (-.010, -.0055, .011), (.010, .0055, .039), white, .0016, 3),
             K.revolve('boot', [(0, .0385), (.0046, .0385), (.0046, .042), (.0038, .051), (0, .051)], white, 20),
             K.box('logo', (-.0045, .0054, .0126), (.0045, .00562, .0152), grey)]
    return parts


@K.model
def video_tower():
    """Back of a computer that lies on its front: the back plate is on top (z = 0). Two graphics cards along x, each with a small
    socket and a big one; the right one is the small socket of the card beside the blue sockets, at the origin."""
    tin, plate = K.material('power_tin', (.62, .63, .62), .38, .7), K.material('power_plate', (.50, .51, .51), .5, .6)
    black, dark = K.material('power_black', (.05, .05, .055), .45), K.material('power_dark', (.02, .02, .022), .7)
    blue = K.material('power_blue', (.05, .22, .55), .45)
    ivory, white = K.material('power_ivory', (.88, .84, .70), .5), K.material('power_paper', (.93, .93, .91), .8)
    gold = K.material('power_rim', (.80, .66, .34), .3, .8)
    mm = lambda *a: tuple(v/1000 for v in a)
    box = lambda n, a, b, m, r=0.: K.box(n, mm(*a), mm(*b), m, r/1000)
    P = []
    for k, y in enumerate((0, 21)):                            # the two cards: bracket with its sockets
        s = box('bracket', (-92, y-9.2, -14), (24, y+9.2, 0), tin)
        hole = K.loft('hole', [_power_ring(.05, -11.8), _power_ring(.05, -.7), _power_ring(.40, 0), _power_ring(.40, 1)], dark)
        K.cut(s, K.move(hole, mm(0, y, 0)))
        for x in (-3.5, 3.5):                                  # room for the bent contacts beside the mouth
            K.cut(s, box('room', (x-1.4, y-3.9, -9.2), (x+1.4, y+3.9, -2.6), dark))
        P += [s, box('tongue', (-4.6, y-.5, -12), (4.6, y+.5, -2), dark)]
        P += [box('rim', (-55, y-5.4, 0), (-19, y+5.4, 5), gold if k == 0 else tin, .8),
              box('insert', (-53.5, y-4, 4.9), (-20.5, y+4, 5.4), ivory if k == 0 else black)]
        P += [box('pin', (-51+3.3*i, y-2.9+2.3*j, 5.3), (-49.7+3.3*i, y-1.7+2.3*j, 5.45), dark) for i in range(9) for j in range(3)]
        P += [K.move(K.revolve('post', [(0, 0), (.0026, 0), (.0026, .0055), (0, .0055)], tin, 6), mm(x, y, 0)) for x in (-59, -15)]
    P += [box('label', (-86, 14, 0), (-66, 27, .25), white), box('label2', (-86, -7, 0), (-68, 6, .25), white)]
    for j in range(2, 5):                                      # empty slots
        P.append(box('blank', (-92, 21*j-9.2, -2), (24, 21*j+9.2, 0), tin))
    x0, x1, y0, y1 = -330, 60, -130, 118
    P += [box('p_right', (24.2, y0, -2), (x1, y1, -.6), plate), box('p_low', (x0, y0, -2), (24, -9.6, -.6), plate),
          box('p_up', (x0, 94.4, -2), (24, y1, -.6), plate)]
    left = box('p_left', (x0, -9.4, -2), (-92.2, 94.2, -.6), plate)
    P += [left, box('case', (x0-2, y0-2, -400), (x1+2, y1+2, -14.2), black, 1),
          box('edge_s', (x0-2, y0-4, -14), (x1+2, y0-.1, 2.5), black),
          box('edge_n', (x0-2, y1+.1, -14), (x1+2, y1+4, 2.5), black),
          box('edge_e', (x1+.1, y0-.1, -14), (x1+4, y1+.1, 2.5), black), box('edge_w', (x0-4, y0-.1, -14), (x0-.1, y1+.1, 2.5), black)]
    P += [box('fan', (-200+dx, 42+dy, -.6), (-192.6+dx, 49.4+dy, -.35), dark) for dx in range(-45, 46, 9) for dy in range(-45, 46, 9) if dx*dx+dy*dy < 2200]
    P += [box('fan2', (-290+dx, 0+dy, -.6), (-284.5+dx, 5.5+dy, -.35), dark) for dx in range(-28, 29, 7) for dy in range(-28, 29, 7) if dx*dx+dy*dy < 900]
    for i in range(4):
        P += [box('usb', (-60+15*i, -38, -.6), (-47+15*i, -23, 1.5), blue), box('usb_in', (-58+15*i, -36, 1.4), (-49+15*i, -31.5, 1.6), dark)]
        P.append(K.move(K.revolve('jack', [(.0018, -.0006), (.0045, -.0006), (.0045, .0015), (.0018, .0015), ], (blue, tin, black, ivory)[i], 16),
                        mm(-53.5+15*i, -50, 0)))
    P += [box('inlet', (-300, -95, -.6), (-262, -62, 3), black, 1), box('head', (-291, -88, 3.1), (-271, -69, 30), black, 3)]
    return K.cut_up(P)


@K.model
def video_room():
    """Dark carpet the tower stands on, and a wall behind it."""
    floor, wall = K.material('power_carpet', (.13, .13, .14), .95), K.material('power_wall', (.66, .67, .68), .9)
    return K.cut_up([K.box('floor', (-1.6, -1.6, -.43), (1.6, 1.2, -.40), floor), K.box('wall', (-1.6, .70, -.40), (1.6, .73, 1.8), wall)])


# Toy backhoe of plastic (Assembly101, toy c04a), mm. Chassis on its belly: x to the slotted front end, top plate at z = 40; two equal groups of four hollow studs.
TB_TOP, TB_GROUPS, TB_PITCH = 40., (-30., 2.5), 6.5


def _tbm():
    return dict(black=K.material('truck_black', (.035, .036, .04), .42),
                grey=K.material('truck_grey', (.23, .26, .255), .5),
                yellow=K.material('truck_yellow', (.93, .60, .02), .38),
                rubber=K.material('truck_rubber', (.03, .03, .032), .85))


def _mb(name, a, b, m, r=0.):
    return K.box(name, tuple(v/1000 for v in a), tuple(v/1000 for v in b), m, r/1000, 2)


def _tube(name, ri, ro, z0, z1, m, at, c=.25, n=20):
    p = [(ri, z0), (ro, z0), (ro, z1-c), (ro-c, z1), (ri+c, z1), (ri, z1-c)] if ri else [(0, z0), (ro-c, z0), (ro, z0+c), (ro, z1), (0, z1)]
    return K.move(K.revolve(name, [(a/1000, b/1000) for a, b in p], m, n), tuple(v/1000 for v in at))


@K.model
def truck_chassis():
    m = _tbm()['black']
    side = [(-62.5, 10), (-54, 0), (54, 0), (62.5, 10), (62.5, 32), (56, 40), (-56, 40), (-62.5, 32)]
    body = K.extrude('body', [(x/1000, z/1000) for x, z in side], -.022, .022, m, axes='xzy')
    K.cut(body, _mb('slot', (47, -7, 8), (70, 7, 34), m))
    parts = [body, _mb('bar', (57, -7.5, 24), (60, 7.5, 28), m), _tube('hole', 2.2, 4.2, TB_TOP-.1, TB_TOP+1.2, m, (43, -9, 0))]
    for g in TB_GROUPS:
        parts += [_tube('stud', 2.0, 3.4, TB_TOP-.05, TB_TOP+4.5, m, (g+sx*TB_PITCH, sy*TB_PITCH, 0)) for sx in (-1, 1) for sy in (-1, 1)]
        parts.append(_tube('ring', 1.6, 2.6, TB_TOP-.05, TB_TOP+.8, m, (g, 0, 0), .2))
    for x in (-38, 38):
        for s in (-1, 1):
            parts.append(K.move(K.revolve('axle', [(.0032, .0217), (.0070, .0217), (.0070, .040), (.0063, .041), (.0032, .041)], m, 20),
                                (x/1000, 0, .014), (-90*s, 0, 0)))
    parts += [_mb('step', (-10, s*24.5-2.6, 14), (12, s*24.5+2.6, 26), m, .8) for s in (-1, 1)]
    return parts


@K.model
def truck_seat():
    """Seat block: hollow below, four pins inside that go into the studs. Rim at z = 0, the seat looks to +x."""
    m = _tbm()['grey']
    base = _mb('base', (-22, -24, 0), (22, 24, 14), m, .8)
    K.cut(base, _mb('hollow', (-19.5, -21, -1), (19.5, 21, 6.5), m))
    parts = [base] + [_tube('pin', 0, 1.7, .5, 6.6, m, (sx*TB_PITCH, sy*TB_PITCH, 0), .35) for sx in (-1, 1) for sy in (-1, 1)]
    back = K.extrude('back', [(x/1000, z/1000) for x, z in ((-20.5, 13.9), (-13, 13.9), (-15, 38), (-20.5, 38))], -.0215, .0215, m, .0008, 2, axes='xzy')
    parts += [back] + [_mb('arm', (-14, s*18.5-3, 13.9), (9, s*18.5+3, 24), m, 1) for s in (-1, 1)]
    parts += [_mb('cushion', (-14, -14, 13.9), (7, 14, 18.5), m, 1.2), _mb('dash', (14, -15, 13.9), (20, 15, 20), m, 1)]
    return parts


@K.model
def yellow_cab():
    """Yellow cab, open below: comes down over the seat block and lies on its deck. Middle of the block in the origin, bonnet towards -x, sloping windscreen towards +x."""
    M = _tbm()
    m = M['yellow']
    P = [_mb('back', (-26, -28, .3), (-22.5, 28, 18), m), _mb('front', (22.5, -28, 6), (26, 28, 18), m)]
    for s in (-1, 1):
        P.append(_mb('side', (-26, min(s*24.5, s*28), .3), (26, max(s*24.5, s*28), 18), m))
        P.append(_mb('sill', (-22.4, min(s*22, s*24.4), 14.1), (22.4, max(s*22, s*24.4), 18), m))
        P.append(_mb('post', (-26, min(s*22.3, s*26.5), 17.9), (-21, max(s*22.3, s*26.5), 52), m))
        P.append(_mb('rail', (-21.1, min(s*22.3, s*26.5), 45), (5, max(s*22.3, s*26.5), 52), m))
        y0, y1 = sorted((s*19.5, s*26.5))
        P.append(K.extrude('pillar', [(x/1000, z/1000) for x, z in ((22.5, 17.9), (26, 17.9), (5, 48), (.5, 48))], y0/1000, y1/1000, m, axes='xzy'))
        for x0, x1 in ((-46, -28), (14, 34)):
            P.append(_mb('fender', (x0, min(s*27.9, s*41), 9), (x1, max(s*27.9, s*41), 12), m, .8))
        P.append(_mb('stripe', (-6, min(s*27.9, s*28.15), 8), (12, max(s*27.9, s*28.15), 13), M['black']))
    P += [_mb('roof_a', (-26, -22.4, 47), (-20, 22.4, 52), m), _mb('roof_b', (-1, -22.4, 47), (5, 22.4, 52), m),
          _mb('bonnet', (-58, -20, .5), (-25.9, 20, 26), m, 2.5)]
    K.cut(P[-1], _mb('hollow', (-55, -17, -1), (-28.5, 17, 23), m))
    P += [_mb('fender_root', (-46, -28.2, 9), (-25.9, 28.2, 12), m),
          K.move(K.revolve('lamp', [(0, 0), (.0045, 0), (.0045, .004), (.003, .006), (0, .006)], M['black'], 16), (-.040, 0, .0258))]
    return P


@K.model
def truck_boom():
    m = _tbm()['yellow']
    out = [(-60, -8), (-30, -22), (20, -24), (58, -6), (66, 14), (54, 20), (42, 4), (14, -6), (-24, -5), (-46, 8), (-58, 8)]
    return [K.extrude('boom', [(x/1000, y/1000) for x, y in out], 0, .016, m, .001, 2)]


@K.model
def truck_wheel():
    M = _tbm()
    return [K.revolve('tyre', [(.010, 0), (.018, 0), (.021, .003), (.021, .015), (.018, .018), (.010, .018)], M['rubber'], 32),
            K.revolve('hub', [(.0074, .001), (.0101, .001), (.0101, .017), (.0074, .017)], M['yellow'], 24)]


@K.model
def truck_bumper():
    m = _tbm()['grey']
    return [_mb('plate', (-22, -9, 0), (22, 9, 4), m, 1), _mb('lip', (-22, 6, 3.9), (22, 9, 14), m, 1)]


@K.model
def truck_table():
    top = K.material('truck_top', (.80, .80, .73), .5)
    return K.cut_up([K.box('top', (-.61, -.40, -.03), (.61, .40, 0), top, .003, 2),
                     K.box('ground', (-1.8, -1.8, -.77), (1.8, 1.6, -.74), K.material('truck_ground', (.10, .10, .11), .9)),
                   K.box('wall', (-1.8, 1.0, -.74), (1.8, 1.03, 1.7), K.material('truck_wall', (.36, .37, .39), .9))])
