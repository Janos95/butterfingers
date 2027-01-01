"""More things of DROID's RAIL lab: the wooden toy box of rail.py with a drawer that really slides."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.rail import _pale_wood, rail_stand


def _drawer(inside, red, wood, knob):
    a, b, h, t = .0745, .0718, .1075, .0085
    y = b-.0075
    f, w, z0, z1 = -a+.0080, y-.0082, t+.0004, h-t-.0045
    d = K.box('drawer', (f, -w, z0), (f+.0065, w, z1), red, .0008, 1)
    back = f+.118
    for lo, hi in (((f+.006, -w+.002, z0), (back, -w+.0085, z1-.004)), ((f+.006, w-.0085, z0), (back, w-.002, z1-.004)),
                   ((back-.0065, -w+.008, z0), (back, w-.008, z1-.004)),
                   ((f+.006, -w+.008, z0), (back-.006, w-.008, z0+.004))):
        K.join(d, K.box_uv(K.box('tray', lo, hi, wood), .3))
    K.join(d, K.move(K.revolve('knob', [(0, 0), (.0052, 0), (.0048, .0050), (.0064, .0085), (.0102, .0115), (.0118, .0160),
            (.0112, .0205), (.0080, .0234), (0, .0246)], knob, 28), (f+.0005, 0, .5*(z0+z1)), (0, -90, 0)))
    if inside:
        orange = K.material('orange_felt', (.80, .26, .03), .9)
        for i, (x, y_, r) in enumerate(((.040, .006, .030), (.026, -.030, .018), (.018, .034, .017))):
            K.join(d, K.move(K.revolve(f'orange_{i}', [(0, -r)]+[(r*cos(q), r*sin(q)) for q in np.linspace(-1.2, 1.2, 9)]+[(0, r)], orange, 28),
                             (f+x+.004, y_, z0+.0030+r)))
    if inside == 'rabbit':
        plush, pink = K.material('rabbit_orange', (.80, .40, .05), .95), K.material('rabbit_pink', (.84, .46, .42), .95)
        white = K.material('rabbit_white', (.86, .84, .80), .95)
        ball = lambda r, tall: [(0, -tall)]+[(r*cos(q), tall*sin(q)) for q in np.linspace(-1.35, 1.35, 13)]+[(0, tall)]
        for x, y_, z, r, tall, m, turn in ((.040, -.018, .066, .020, .019, plush, (0, 0, 0)),
                (.034, -.048, .066, .0125, .026, plush, (0, 0, 0)), (.050, -.032, .078, .006, .012, plush, (20, 0, 0)),
                (.043, -.017, .080, .009, .007, white, (0, 0, 0)),
                                           (.022, -.004, .058, .0065, .021, pink, (55, 50, 0)), (.024, .010, .054, .0065, .021, pink, (70, 20, 0))):
            K.join(d, K.move(K.revolve('rabbit', ball(r, tall), m, 24), (f+x, y_, z), turn))
    return d


@K.model
def rail_toy_box(inside='orange', most=.112, rgb=(.62, .035, .015), drawer=True):
    """Wooden toy box, 149 mm deep, 144 mm wide and 107 mm high, with a slot in its lid; joint `drawer`, a red drawer with a round wooden knob, comes out towards -x.
    The origin is on the table under the middle of the lid. inside: '', 'orange' (felt toys that lie in the drawer, fixed to it) or 'rabbit' (and a plush rabbit on them).
    drawer=False: only the box, for a recording in which rail_toy_drawer is pulled out completely."""
    wood, red = K.material('toybox_wood', rough=.5, image=_pale_wood(K.TEX/'toybox_wood.jpg')), K.material('toybox_red', rgb, .42)
    knob = K.material('toybox_knob', (.72, .45, .27), .5)
    a, b, h, t = .0745, .0718, .1075, .0085
    base = K.box_uv(K.extrude('box', K.rounded_rect((-a, -b), (a, b), .007, 5), 0, t, wood, .0015, 2), .3)
    x0, x1, y = -a+.0075, a-.0075, b-.0075
    for lo, hi in (((x0, -y, t-.0002), (x1, -y+.0075, h-t+.0002)), ((x0, y-.0075, t-.0002), (x1, y, h-t+.0002)),
                   ((x1-.0075, -y+.0070, t-.0002), (x1, y-.0070, h-t+.0002))):
        K.join(base, K.box_uv(K.box('side', lo, hi, wood), .3))
    lid = K.extrude('lid', K.rounded_rect((-a, -b), (a, b), .007, 5), h-t, h, wood, .0015, 2)
    K.box_uv(lid, .3)
    K.cut(lid, K.extrude('slot', K.rounded_rect((-.0045, -.030), (.0045, .030), .0044, 6), h-.03, h+.01, K.material('toybox_dark', (.25, .18, .10), .8)))
    K.join(base, lid)
    base.name = 'box'
    if not drawer:
        return [base]
    d = _drawer(inside, red, wood, knob)
    d.name = 'drawer'
    return [base, d], {'drawer': dict(joint='slide', axis=[-1., 0., 0.], limits=[0., most], q0=0.)}


@K.model
def toy_baguette(length=.107, width=.033, height=.030, bend=.004):
    """Toy bread stick of firm foam, baked orange on top, with four shallow slanting folds. Lies on z = 0 along x."""
    pale, crust = K.material('baguette_pale', (.80, .56, .24), .45), K.material('baguette_crust', (.84, .42, .045), .35)
    loops = []
    for k in range(41):
        u = -1+k/20
        w = max(.10, (1-abs(u)**5)**.5)*(1-.05*abs(np.sin(4.5*np.pi*(u+1)/2)))
        x, y = .5*length*np.sin(u*pi/2)**1 if abs(u) > .999 else .5*length*u, bend*(1-u*u)
        loops.append([(x, y+.5*width*w*cos(q), .5*height*(1+w*np.sign(sin(q))*abs(sin(q))**.9)) for q in np.linspace(0, 2*pi, 36, endpoint=False)])
    b = K.loft('baguette', loops, pale)
    K.paint(b, crust, lambda c, n: n.z > .55 and abs(c.y) < .27*width and abs(c.x) < .44*length)
    return [b]


def _dark_granite(path):
    n = 1024
    grain = np.random.default_rng(5).random((n, n))
    grain = .5*grain+.5*(grain+np.roll(grain, 1, 0)+np.roll(grain, 1, 1)+np.roll(grain, (1, 1), (0, 1)))/4
    big = .5*T._noise(n, n, (90, 90), 61)+.5*T._noise(n, n, (30, 6), 62)
    rgb = T._mix([.075, .078, .088], [.27, .275, .29], np.clip(big*1.2-.1, 0, 1))
    rgb = np.where((grain > .74)[..., None], [.62, .63, .65], rgb)
    return T._save(path, np.where((grain < .27)[..., None], [.015, .015, .02], rgb))


def _carpet(path):
    n = 1024
    thread = np.random.default_rng(6).random((n, n))
    rib = .5+.5*np.sin(np.arange(n)*2*np.pi/8)[None]
    return T._save(path, T._mix([.23, .235, .205], [.44, .445, .40], np.clip(.45*thread+.25*rib+.3*T._noise(n, n, (40, 40), 63), 0, 1)))


def _sheet(path, border, rows, seed):
    """A printed sheet: a border, a few lines of grey print, a small dark picture."""
    h, w = 256, 512
    im = np.ones((h, w, 3))*[.86, .86, .83]
    rng = np.random.default_rng(seed)
    for k in range(rows):
        y, x1 = 60+k*36, int(rng.uniform(320, 440))
        im[y:y+9, 80:x1] = np.where((rng.random((1, x1-80)) > .35)[..., None], [.30, .30, .32], im[y:y+9, 80:x1])
    if border is not None:
        im[:24], im[-24:], im[:, :24], im[:, -24:] = border, border, border, border
        im[130:200, 200:320] = [.16, .10, .06]
    return T._save(path, im)


@K.model
def rail_counter(width=.325, right=.308, rod=.0060, stand=.0300, ground=-.705, h=1.75):
    """Black cupboard under a dark granite counter in the office corner of the lab, with the room around it. The origin is at the outer hinge corner of the left door of the pair, at the
    height of the arm's base; x goes into the cupboard, y to the left along its face. Joint `door`: from shut (0) outwards (-x). Its upright bar handle: rod = radius, stand = the bar's middle before the face."""
    black, edge = K.material('counter_black', (.060, .062, .062), .55), K.material('counter_bar', (.016, .016, .017), .4)
    stone = K.material('dark_granite', rough=.28, image=_dark_granite(K.TEX/'dark_granite.jpg'))
    floor = K.material('office_carpet', rough=.95, image=_carpet(K.TEX/'office_carpet.jpg'))
    navy, dark = K.material('office_navy', (.035, .035, .070), .6), K.material('office_dark', (.065, .065, .070), .8)
    white = K.material('office_white', (.70, .70, .68), .5)
    clear, steel = K.material('bag_grey', (.45, .47, .50), .35), K.material('post_steel', (.62, .62, .62), .3, .9)
    lo, hi, t = ground+.008, -.0150, .018                 # lower and upper edge of the doors, their thickness
    end, left = -width-.003-right, 1.17
    deep = .60

    def bar(y, z, name='bar', rounds=16):
        """Bar 156 mm long on two posts 96 mm apart; z is its middle."""
        b = K.move(K.revolve(name,
                             K.densify([(0, -.078), (rod-.0008, -.078), (rod, -.0772), (rod, .0772), (rod-.0008, .078), (0, .078)], .004),
                             edge, rounds), (-stand, y, z))
        for s in (-.048, .048):
            K.join(b, K.sweep('post', [(-stand+.002, y, z+s), (.0004, y, z+s)], K.circle(.0038, 12), edge, (0, 0, 1)))
        return b

    parts = []
    # The door that turns, and its fixed neighbour.
    door = K.box('door', (0, -width, lo), (t, 0, hi), black, .0008, 1)
    K.join(door, bar(-width+.040, -.185))
    pair = K.box('door_right', (0, end, lo), (t, -width-.003, hi), black, .0008, 1)
    parts.append(K.join(pair, bar(-width-.003-.040, -.185)))
    # Carcass, open behind the door; a shelf with a clear box and a white bag.
    c = t+.0006
    for name, p, q in (('side', (c, .0004, lo), (deep, .0184, hi)),
                       ('middle', (c+.02, -width-.012, lo), (deep, -width+.004, hi)),
                       ('bottom', (c, -width+.0044, lo), (deep, .0002, lo+.018)),
                       ('back', (deep-.012, -width+.0044, lo+.0184), (deep, .0002, hi)),
                       ('shelf', (c+.02, -width+.0044, -.330), (deep-.0125, .0002, -.312)), ('lid', (c, -width+.0044, hi-.006), (deep-.0125, .0002, hi))):
        parts.append(K.box(name, p, q, black, .0005, 1))
    box = K.box('bin', (.05, -.300, -.3115), (.30, -.110, -.150), clear, .001, 1)
    K.cut(box, K.box('bin', (.054, -.296, -.3070), (.296, -.114, -.1), clear))
    parts += [box, K.box('tissue', (.06, -.290, lo+.0186), (.30, -.130, lo+.20), white, .03, 4)]
    # Two waste fronts at the left, open above, with bags hanging over the rims.
    for i, (y0, y1) in enumerate(((.0215, .386), (.390, .772))):
        parts += [K.box(f'waste_{i}', (0, y0, lo), (t, y1, -.130), black, .0008, 1),
                  K.box(f'waste_side_{i}', (c, y1-.012, lo), (deep, y1+.0035, hi), black, .0005, 1),
                  K.box(f'waste_back_{i}', (deep-.012, y0+.001, lo), (deep, y1-.0125, hi), black)]
        rim = [(.055, y0+.05, -.085), (.05, .5*(y0+y1), -.105), (.055, y1-.06, -.085), (.30, y1-.05, -.070),
               (.33, .5*(y0+y1), -.070), (.30, y0+.05, -.070), (.055, y0+.05, -.085)]
        parts.append(K.sweep(f'bag_{i}', K.smooth(rim, 6), [(.007*a, .026*b) for a, b in K.circle(1., 12)], clear, (0, 0, 1)))
        parts.append(bar(y1-.040 if i == 0 else y0+.040, -.330, f'waste_bar_{i}', 12))
    parts.append(K.box('cupboard_left', (0, .7765, lo), (deep, left, hi), black, .001, 1))
    for name, y0, y1, z0, z1, col, rows, seed in (('paper_only', .045, .325, -.362, -.243, None, 2, 3),
            ('recycling', .485, .735, -.390, -.175, (.02, .16, .50), 1, 4)):
        s = K.box(name, (-.0014, y0, z0), (-.0002, y1, z1), K.material(f'sheet_{name}', rough=.5, image=_sheet(K.TEX/f'sheet_{name}.jpg', col, rows, seed)))
        parts.append(K.fit_uv(s, (y0, z0), (y1, z1), (1, 2), True))
    top = K.box('stone', (-.022, end-.0015, hi+.0010), (.665, left+.02, .030), stone, .003, 2)
    parts.append(K.box_uv(top, .45))
    parts += [K.box('gable', (-.010, end-.030, ground+.0002), (.667, end-.002, h-.001), dark, .001, 1),
              K.box('wall_back', (.6675, end-.030, ground), (.77, 2.6, h), navy),
              K.box('seam', (.6655, .30, .0304), (.6673, .304, h-.001), steel)]
    # What stands on the stone: guillotine, two hole punches, sharpener, tub of pens, staple remover, a black tray.
    maple, grey = K.material('cutter_board', (.62, .42, .17), .5), K.material('cutter_grey', (.10, .10, .11), .5)
    cut = K.box('cutter', (.24, .235, .0304), (.60, .545, .050), maple, .003, 2)
    for p, q in (((.55, .205, .0304), (.61, .56, .066)), ((.18, .205, .0304), (.55, .232, .062))):
        K.join(cut, K.box('cutter', p, q, grey, .004, 2))
    parts.append(cut)
    for i, (x, y, a) in enumerate(((.27, .015, 12), (.41, .085, 78))):
        p = K.box('punch', (-.045, -.105, 0), (.045, .105, .072), edge, .020, 4)
        K.join(p, K.box('punch', (-.0465, -.095, .018), (-.0452, .095, .034), white, .0004, 1))
        p.name = f'punch_{i}'
        parts.append(K.move(p, (x, y, .0304), (0, 0, a)))
    parts.append(K.box('sharpener', (.44, -.225, .0304), (.60, -.135, .130), edge, .012, 3))
    tub = K.loft('tub', [K.rounded_rect((-a, -b), (a, b), .02,
            6) and [(x, y, z) for x, y in K.rounded_rect((-a, -b), (a, b), .02, 6)] for a, b, z in ((.068, .080, 0),
            (.080, .092, .165))], K.material('tub_clear', (.42, .45, .48), .25))
    parts += [K.move(tub, (.50, -.480, .0304)), K.box('tub_lid', (.415, -.578, .1958), (.585, -.382, .212), white, .006, 3),
              K.box('tray', (.36, .60, .0304), (.62, .80, .14), edge, .01, 2),
              K.box('eraser', (.40, -.612, .0304), (.47, -.5805, .115), edge, .004, 2)]
    pens = [(.85, .22, .02), (.05, .35, .12), (.05, .10, .45), (.75, .60, .10)]
    for k in range(14):
        parts.append(K.box(f'pen_{k}', (.4190, -.545+.0095*k, .050+.018*(k*7 % 5)),
                           (.4205, -.538+.0095*k, .066+.018*(k*7 % 5)), K.material(f'pen_{k%4}', pens[k % 4], .4)))
    red = K.material('remover_red', (.45, .045, .02), .4)
    for i, a in enumerate((-28, 28)):
        r = K.extrude(f'remover_{i}', [(0, -.008), (.030, -.010), (.052, -.004), (.052, .004), (.030, .010), (0, .008)], 0, .010, red, .002, 2)
        parts.append(K.move(r, (.030, -.205+.012*(-1)**i, .0306), (0, 0, 170+a)))
    # The room: carpet, a white filing cabinet, a paper box, the glass office at the right, a wooden wall.
    pale, wood = K.material('filing', (.56, .57, .58), .45), K.material('office_wood', (.060, .050, .042), .6)
    glass = K.material('office_glass', (.030, .040, .050), .12)
    parts += [K.box_uv(K.box('floor', (-3.2, -4.2, ground-.08), (4.4, 2.6, ground), floor), .5),
              K.box('ceiling', (-3.2, -4.2, h), (4.4, 2.6, h+.08), white),
              K.box('wall_left', (-3.2, 2.6, ground), (4.4, 2.7, h), white),
              K.box('wall_rear', (-3.3, -4.2, ground), (-3.2, 2.7, h), white),
              K.box('wall_far', (4.4, -4.2, ground), (4.5, 2.7, h), dark),
              K.box('wall_right', (-3.2, -4.3, ground), (4.4, -4.2, h), wood)]
    parts += [K.box('filing', (.05, left+.10, ground+.0002), (.62, left+.56, -.10), pale, .004, 2)]+[K.box(f'filing_{k}',
                    (.0360, left+.115, ground+.03+.185*k), (.0498, left+.545, ground+.205+.185*k), pale, .004,
                    2) for k in range(3)]
    parts += [K.box('paper_box', (.90, end-.50, ground+.0002), (1.22, end-.10, -.28), white, .006, 2),
              K.box('office_glass', (1.10, -2.2, ground+.10), (1.112, end-.62, h-.12), glass),
              K.box('office_glass_2', (1.112, -2.212, ground+.10), (3.2, -2.2, h-.12), glass)]
    parts += [K.box(f'frame_{k}', p, q, white, .002, 1) for k, (p, q) in enumerate((((1.08, end-.619, ground+.0002), (1.13, end-.57, h-.001)),
            ((1.08, -2.26, ground+.0002), (1.111, -2.2125, h-.001)),
            ((1.0995, -2.199, ground+.0002), (1.13, end-.6192, ground+.0998))))]
    parts.append(K.box('screen', (1.095, -1.90, .42), (1.0990, -1.50, .72), K.material('office_screen', (.10, .42, .75), .3, emit=1.5)))
    lamp = K.material('office_lamp', (1., .98, .94), .5, emit=26.)
    parts += [K.box(f'lamp_{i}', (x, y, h-.03), (x+.6, y+.6, h-.0004), lamp) for i, (x, y) in enumerate(((-1.5, .3), (-.75, -1.5), (.0, 1.3), (1.6, -1.2)))]
    door.name = 'door'
    return parts+[door], {'door': dict(joint='hinge', axis=[0., 0., -1.], limits=[0., 1.6], q0=0.)}


def _cherry(path, dark=(.36, .135, .055), light=(.56, .265, .125)):
    n = 1536
    long, fine = T._noise(n, n, (90, 4), 71), T._noise(n, n, (420, 9), 72)
    return T._save(path, T._mix(list(dark), list(light), np.clip(.55*long+.45*fine, 0, 1)))


@K.model
def cherry_desk(size=(.36, .67), ground=-.73, card=.171, plank=None, pale=False):
    """Low table with a thick reddish top on black legs, z = 0 is its top and the origin its corner towards the arm's right. Behind its rear edge a sheet of cardboard with red print stands upright.
    plank: (y0, y1, height) of a pale wooden board that stands before the cardboard, with torn foam at its foot. pale: the top as brighter pictures of it show it."""
    wood = _cherry(K.TEX/'cherry_pale.jpg', (.50, .235, .080), (.72, .40, .165)) if pale else _cherry(K.TEX/'cherry.jpg')
    top, black = K.material('cherry', rough=.38, image=wood), K.material('desk_black', (.025, .025, .028), .45)
    a, b = size
    board = K.extrude('top', K.rounded_rect((0, 0), (a, b), .022, 8), -.027, 0, top, .010, 5)
    K.box_uv(board, .62)
    for d in board.data.uv_layers['UVMap'].data:
        d.uv = d.uv[1], d.uv[0]
    parts = [board] + [K.box(f'leg_{i}', (x, y, ground), (x+.045, y+.045, -.0272), black, .003,
                             1) for i, (x, y) in enumerate(((.05, .06), (a-.095, .06), (.05, b-.105), (a-.095, b-.105)))]
    paper, ink = K.material('carton_brown', (.50, .345, .19), .85), K.material('carton_ink', (.50, .085, .045), .8)
    light = K.material('carton_tape', (.66, .48, .30), .5)
    x = a-.012
    parts.append(K.box('carton', (x, .055, .0004), (x+.005, b-.015, card), paper, .0008, 1))
    parts.append(K.box('carton_tape', (x-.0008, b-.175, .012), (x-.0001, b-.095, .040), light))
    n = 0
    for y, w in ((b-.060, .010), (b-.078, .012), (b-.190, .003), (b-.200, .010), (b-.222, .003), (b-.245, .012),
                 (b-.265, .010), (b-.285, .003), (b-.295, .010)):  # rows of red letters, only as bars
        parts.append(K.box(f'carton_ink_{n}', (x-.0006, y-w, .014), (x-.0001, y, .036), ink))
        n += 1
    for y0, z0 in ((.115, .040), (.160, .040), (.115, .075), (.160, .075)):
        parts.append(K.sweep(f'carton_mark_{n}',
                             [(x-.0008, y0, z0), (x-.0008, y0+.030, z0+.013), (x-.0008, y0+.060, z0), (x-.0008, y0+.030, z0-.013), (x-.0008, y0, z0)],
                             K.circle(.0006, 6), ink, (1, 0, 0)))
        n += 1
    if plank:
        pale, foam = K.material('toybox_wood', rough=.5, image=_pale_wood(K.TEX/'toybox_wood.jpg')), K.material('foam_torn', (.86, .80, .66), .8)
        y0, y1, h = plank
        parts.append(K.box_uv(K.box('plank', (x-.0065, y0, .006), (x-.0010, y1, h), pale, .0006, 1), .3))
        parts.append(K.extrude('foam', [(x-.045, y0+.004), (x-.026, y0-.002), (x-.012, y0+.050), (x-.010, y0+.128),
                                        (x-.020, y0+.130), (x-.026, y0+.085), (x-.034, y0+.060)], .0003, .0035, foam))
    return parts


@K.model
def bell_pepper(r=.0310, height=.064, rgb=(.86, .70, .03)):
    """Toy sweet pepper with four lobes and a green stalk. Stands on z = 0."""
    skin, green = K.material('pepper_skin', rgb, .32), K.material('pepper_stalk', (.12, .36, .05), .5)
    ring = lambda u, w: [(r*w*(1-.10*w*(1-abs(cos(2*q))**.7))*cos(q), r*w*(1-.10*w*(1-abs(cos(2*q))**.7))*sin(q),
                          height*u) for q in np.linspace(0, 2*pi, 64, endpoint=False)]
    loops = []
    for u, w in ((0, .35), (.015, .52), (.06, .70), (.18, .82), (.4, .92), (.65, 1.), (.84, .97), (.94, .82), (.985, .58), (1., .35)):
        while loops and height*(u-low[0]) > .0042:                               # rings at most 4 mm apart, between the shape's own
            n = int(np.ceil(height*(u-low[0])/.004))
            low = (low[0]+(u-low[0])/n, low[1]+(w-low[1])/n)
            loops.append(ring(*low))
        low = (u, w)
        loops.append(ring(u, w))
    body = K.loft('pepper', loops, skin)
    return [K.join(body, K.sweep('stalk',
                                 K.smooth([(0, 0, height-.004), (.001, 0, height+.008), (.006, .002, height+.017)], 4),
                                 K.circle(.0036, 12), green, (0, 1, 0)))]


@K.model
def toy_corn(length=.112, r=.0190, rgb=(.88, .70, .02)):
    """Toy corn cob, eight ribs of yellow corn along it. Lies on z = 0 along x."""
    skin = K.material('corn_skin', rgb, .38)
    loops = []
    for k in range(33):
        u = -1+k/16
        w = max(.12, (1-abs(u)**3.2)**.5)*(1-.10*u)
        loops.append([(.5*length*u, r*w*(1-.055*(1-abs(cos(4*q))))*cos(q),
                       r+r*w*(1-.055*(1-abs(cos(4*q))))*sin(q)) for q in np.linspace(0, 2*pi, 64, endpoint=False)])
    return [K.loft('corn', loops, skin)]


@K.model
def amber_tub(r=.0560, foot=.0500, height=.060, wall=.0016):
    """Open tub of orange see-through plastic (opaque here). Stands on z = 0."""
    amber = K.material('tub_amber', (.62, .22, .02), .25)
    return [K.revolve('tub', [(0, 0), (foot-.002, 0), (foot, .002), (r-.0006, height-.001), (r-.0012, height),
                              (r-wall, height-.0010), (foot-wall+.0003, .0036), (foot-wall-.002, .0020),
                              (0, .0020)], amber, 72)]


@K.model
def tall_pot(r=.0471, height=.0625, wall=.0012, handle=.052):
    """Steel pot, 94 mm wide and 62 mm high, with a bent-out rim and a wire loop at both ends of its x axis (`handle`: how high they sit). Stands on z = 0."""
    mat, b = K.material('tall_pot_steel', (.52, .50, .47), .26, .92), r-.0026
    line = [(0, .0012), (b-.006, .0012), (b-.0045, 0), (b-.002, .0004), (b-.0004, .0022), (b, .0050)]+[(b, z) for z in np.linspace(.010, height-.0062, 7)]
    line += [(b+.0008, height-.0040), (r-.0004, height-.0018), (r, height-.0009), (r-.0004, height-.0002),
             (r-.0011, height), (r-.0018, height-.0006), (b+.0006-wall, height-.0044), (b-wall, height-.0066)]
    line += [(b-wall, z) for z in np.linspace(height-.012, .009, 7)]+[(b-wall-.0008, .0050), (b-wall-.0030, .0028),
            (b-wall-.006, .0024), (.022, .0024), (0, .0024)]
    pot = K.revolve('pot', line, mat, 96)
    for s in (-1, 1):
        way = [(s*(b-.0004), -.0165, handle), (s*(r+.008), -.0175, handle), (s*(r+.015), -.0135, handle-.0003),
               (s*(r+.0215), -.0070, handle-.0006), (s*(r+.0215), .0070, handle-.0006), (s*(r+.015), .0135, handle-.0003),
               (s*(r+.008), .0175, handle), (s*(b-.0004), .0165, handle)]
        K.join(pot, K.sweep(f'handle_{s}', K.smooth(way, 3), K.circle(.0011, 10), mat, (0, 0, 1)))
    pot.name = 'pot'
    return [pot]


def _expo(path):
    """Print of a whiteboard marker, unrolled: along u round the barrel, along v from its foot to the cap. The name begins at the cap."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 1024, 1024
    im = Image.new('RGB', (h, w), (236, 236, 234))                              # drawn lying, cap at the left
    d = ImageDraw.Draw(im)
    d.rectangle([0, 250, h, 860], fill=(16, 16, 18))
    d.rectangle([604, 330, 964, 520], fill=(236, 236, 234))
    d.text((784, 425), 'low odor', fill=(16, 16, 18), font=ImageFont.load_default(84), anchor='mm')
    d.text((784, 640), 'dry erase', fill=(200, 200, 200), font=ImageFont.load_default(60), anchor='mm')
    d.text((309, 430), 'EXPO', fill=(244, 244, 244), font=ImageFont.load_default(230), anchor='mm', stroke_width=7, stroke_fill=(244, 244, 244))
    im.rotate(-90, expand=True).save(path)
    return path


@K.model
def expo_marker(r=.0088, length=.1165, cap=.033):
    """Whiteboard marker lying along x, its black cap at +x, white barrel with a black print. The origin is in its middle, on its axis."""
    black, white = K.material('expo_black', (.022, .022, .025), .30), K.material('expo_white', (.86, .86, .85), .30)
    label = K.material('expo_label', rough=.32, image=_expo(K.TEX/'expo_label.png'))
    a, c = length/2, length/2-cap
    z0, z1 = -a+.0215, c-.0115
    line = [(0, -a), (r*.78, -a), (r*.94, -a+.0009), (r*1.02, -a+.0030), (r*1.02, z0-.0010), (r*.985, z0),
            (r*.985, .5*(z0+z1)), (r*.985, z1), (r*1.02, z1+.0010), (r*1.02, c-.0006), (r*.97, c), (r, c+.0006),
            (r, c+.018), (r*.97, a-.0085), (r*.84, a-.0070), (r*.80, a-.0010), (r*.70, a), (0, a)]
    pen = K.revolve('marker', K.densify(line, .004), white, 40)
    K.paint(pen, black, lambda q, n: q.z > c+.0002)
    K.paint(pen, label, lambda q, n: z0 < q.z < z1 and abs(n.z) < .3)
    uv, slot, me = pen.data.uv_layers['UVMap'].data, len(pen.data.materials)-1, pen.data
    for p in me.polygons:
        if p.material_index == slot:
            for i in p.loop_indices:
                uv[i].uv = uv[i].uv[0], (me.vertices[me.loops[i].vertex_index].co.z-z0)/(z1-z0)
    K.move(pen, (0, 0, 0), (0, 90, 0))
    return [pen]


@K.model
def rail_stand_low(clamps=(-.058, .217), edge=.352, tip=.388):
    """rail_stand with its two clamps as they sat in July 2023: further to the left, their black jaws bent down over the table's edge to 80 mm under the arm's base (tips triangulated to 1 cm)."""
    orange, black = K.material('clamp_orange', (.80, .13, .02), .45), K.material('clamp_black', (.02, .02, .022), .5)
    parts = rail_stand(clamps=())
    for i, y in enumerate(clamps):
        parts += [K.box(f'clamp_{i}', (.262, y-.012, .0004), (edge+.012, y+.012, .020), black, .004, 2),
                  K.box(f'grip_{i}', (.200, y-.011, .0002), (.2615, y+.011, .020), orange, .005, 2),
                  K.box(f'jaw_{i}', (edge+.0015, y-.012, -.080), (tip, y+.012, .0002), black, .004, 2)]
    return parts
