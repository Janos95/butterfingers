"""Things of the office kitchens in the DROID recordings of (IRIS): white cupboards that are pulled open by their bars."""
from math import atan2, cos, degrees, hypot, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from models import kit as K
from models import textures as T
from models.lab_tableware import lab_stand
from models.lounge_cutlery import _fork
from models.sink_basket import _pull


def _grain(path, light, dark, n=1024, lines=70):
    """Wood, the grain along u."""
    return T._save(path, T._mix(light, dark, np.clip(.6*T._noise(n, n, (lines, 2), 3)+.6*T._noise(n, n, (lines//4, 1), 4), 0, 1)))


def _planks(path):
    """Grey-brown floor boards, along u, 8 to a picture."""
    n = 1024
    a = np.clip(.7*T._noise(n, n, (90, 3), 5)+.4*T._noise(n, n, (8, 1), 4), 0, 1)
    rgb = np.array(T._mix([.46, .42, .38], [.27, .24, .21], a))
    r = np.random.default_rng(2)
    for i in range(8):
        rgb[i*128:(i+1)*128] *= .88+.24*r.random()
        rgb[i*128:i*128+2] *= .6
        k = r.integers(0, n)
        rgb[i*128:(i+1)*128, k:k+3] *= .6
    return T._save(path, np.clip(rgb, 0, 1))


def _posters(path):
    """A wall full of printed notices, white with coloured heads."""
    w, h = 1400, 1000
    im = Image.new('RGB', (w, h), (120, 118, 112))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(5)
    heads = [(170, 40, 40), (40, 70, 140), (150, 170, 50), (60, 60, 65), (40, 100, 160), (190, 90, 50)]
    for i in range(7):
        for j in range(3):
            x, y = 8+i*199, 8+j*331
            d.rectangle([x, y, x+190, y+320], fill=(206, 206, 202))
            d.rectangle([x, y, x+190, y+46], fill=heads[r.integers(6)])
            if r.random() < .3:
                d.rectangle([x+8, y+60, x+182, y+170], fill=heads[r.integers(6)])
            for k in range(20):
                a = y+60+k*13
                d.line([(x+10, a), (x+10+int(60+110*r.random()), a)], fill=(120, 120, 124), width=4)
    im.save(path)
    return path


def _panel_door(name, front, y0, y1, z0, z1, thick, mat):
    """A plain white cupboard door whose outside lies at x = front."""
    return K.box(name, (front, y0, z0), (front+thick, y1, z1), mat, .0012, 2)


@K.model
def candy_office(ground=-.872, h=1.60):
    """White office kitchen row with a wall on its right (y = -.79): counter (its top is z = 0) with two holes for waste, below it a cupboard with two doors, of which the right one opens (`door`, 0 shut), a drawer
    that stands open, more fronts; wall cabinets, one open, the room. x points to the wall behind the counter. Origin: under the foot of the robot's arm, as it stood on 25 May 2023."""
    white, inner = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_inner', (.80, .80, .78), .6)
    wall, side_wall = K.material('candy_wall', (.80, .80, .73), .9), K.material('candy_wall_side', (.76, .77, .74), .9)
    steel, dark = K.material('candy_steel', (.55, .55, .54), .3, .9), K.material('candy_dark', (.06, .06, .06), .6)
    black = K.material('candy_black', (.03, .03, .032), .5)
    birch = K.material('candy_birch', rough=.45, image=_grain(K.TEX/'candy_birch.jpg', [.80, .58, .32], [.68, .45, .22]))
    front, edge, back, end, left = .5005, .4945, 1.0745, -.7900, 1.55       # doors' outside, counter's edge, wall behind, wall on the right, end of the row
    seam, low, zt = -.3205, -.750, -.0475
    parts = []
    # Counter with two holes, their steel frames, splash behind and on the right.
    top = K.box('counter', (edge, end+.0003, -.036), (back-.0003, left, 0), white, .0015, 2)
    holes = (((.625, -.195), (.994, -.025)), ((.625, -.580), (.950, -.5126)))
    for i, (a, b) in enumerate(holes):
        K.cut(top, K.box(f'hole_{i}', (*a, -.1), (*b, .1), white))
        o = K.box(f'frame_{i}', (a[0]+.0003, a[1]+.0003, -.030), (b[0]-.0003, b[1]-.0003, .0012), steel)
        t = .010 if i == 0 else .004
        K.cut(o, K.box('in', (a[0]+t, a[1]+t, -.1), (b[0]-t, b[1]-t, .1), steel))
        parts.append(o)
    parts += [top, K.box('hole_plate', (.9515, -.660, .0003), (.9665, -.490, .0025), steel),
              K.box('splash', (1.041, -.7565, .0003), (back-.0003, left, .100), white, .0015, 2),
              K.box('splash_side', (edge-.002, end+.0003, .0003), (back-.0003, -.7570, .106), white, .0015, 2)]
    # Carcase: upright boards, floor, back; the wide front boards.
    x0 = front+.0200
    up = lambda name, a, b, x=x0: K.box(name, (x, a, ground+.0003), (back-.002, b, -.0365), inner)
    parts += [up('board_end', end+.0005, -.7445, edge+.004), up('board_mid', seam-.018, seam+.004),
              up('board_left', .100, .126), up('board_3', .545, .565), up('board_4', 1.02, 1.04),
              up('board_5', left-.018, left)]
    parts += [K.box('cupboard_floor', (x0, -.7440, -.753), (back-.0205, seam-.0185, -.735), inner),
              K.box('cupboard_back', (back-.020, -.7440, ground+.0003), (back-.0025, seam-.0185, -.0368), inner),
              K.box('toe', (front+.075, -.7440, ground+.0003), (front+.090, seam-.0185, -.7535), dark),
              K.box('under_hole', (.60, -.2150, ground+.0003), (1.02, -.0050, -.045), black)]
    parts += [K.box(f'toe_{i}', (front+.075, a, ground+.0003), (front+.090, b, -.7535),
                    dark) for i, (a, b) in enumerate(((seam+.0045, .0995), (.1265, .5445), (.5655, 1.0195), (1.0405, left-.0185)))]
    parts += [K.box(f'rail_{i}', (x0, a, -.0900), (x0+.018, b, -.0368), white) for i, (a, b) in enumerate(((-.7440, seam-.0185), (seam+.0045, .0995)))]
    bar = lambda name, y: _pull(name, ((front-.0002, y, -.1955), (front-.0002, y, -.0886)), (-.0303, 0, 0), steel, .0045)
    parts += [_panel_door('door_left', front, seam+.0015, .0990, low, zt, .0192, white), bar('bar_left', -.2815)]
    parts += [_panel_door('front_low', front, .1275, .5430, low, -.210, .0192, white),
              _pull('bar_low', ((front-.0002, .165, -.36), (front-.0002, .165, -.25)), (-.0303, 0, 0), steel, .0045)]
    for i, (a, b) in enumerate(((.5670, 1.0270), (1.0290, left-.001))):
        parts += [_panel_door(f'front_top_{i}', front, a, b, -.205, zt, .0192, white), _panel_door(f'front_{i}', front, a, b, low, -.208, .0192, white),
                  _pull(f'bar_{i}', ((front-.0002, (a+b)/2-.055, -.125), (front-.0002, (a+b)/2+.055, -.125)), (-.0303, 0, 0), steel, .0045),
                  K.move(K.revolve(f'lock_{i}', [(0, 0), (.011, 0), (.011, .003), (0, .003)], steel, 24), (front-.0002, a+.05, -.085), (0, -90, 0))]
    # The drawer left of the doors stands open, nothing moves it.
    f, y0, y1 = .2230, .155, .5150
    parts += [_panel_door('drawer_front', f, .1275, .5430, -.205, zt, .0190, white),
              K.box_uv(K.box('drawer_side_r', (f+.0193, y0, -.185), (.760, y0+.0135, -.083), birch, .001, 1), 1.5),
              K.box_uv(K.box('drawer_side_l', (f+.0193, y1-.0135, -.185), (.760, y1, -.083), birch, .001, 1), 1.5),
              K.box_uv(K.box('drawer_floor', (f+.0193, y0+.0137, -.175), (.760, y1-.0137, -.165), birch), 1.5),
              K.box_uv(K.box('drawer_back', (.746, y0+.0137, -.1647), (.760, y1-.0137, -.090), birch), 1.5)]
    parts += [K.box(f'runner_{i}', (.30, y, -.150), (.98, y+.010, -.108), steel) for i, y in enumerate((y0-.0105, y1+.0005))]
    # The grey bin inside of the cupboard.
    grey = K.material('candy_bin', (.52, .53, .56), .5)
    loop = lambda d, z: [(x, y, z) for x, y in K.rounded_rect((.552+d, -.640+d), (1.010-d, -.360-d), .030, 5)]
    b = K.loft('grey_bin',
               [loop(.030, -.7347), loop(.012, -.230), loop(0, -.228), loop(0, -.126), loop(.012, -.124), loop(.016, -.126), loop(.040, -.700)],
               grey)
    parts += [b, K.box('bin_label', (.5505, -.532, -.243), (.5517, -.470, -.233), K.material('candy_red', (.55, .05, .05), .5)),
              K.box('bin_grip', (.5505, -.560, -.195), (.5517, -.440, -.150), K.material('candy_bin_dark', (.30, .31, .33), .6))]
    parts += [K.move(K.revolve(f'bin_eye_{i}', [(0, 0), (.016, 0), (.016, .0012), (0, .0012)], black, 24),
                     (.5517, y, -.160), (0, -90, 0)) for i, y in enumerate((-.408, -.592))]
    # Wall cabinets: the right one is an open case, its door stands half open.
    xf, zb, zh = .800, .480, 1.25
    parts += [K.box('upper', (xf+.0195, seam+.001, zb+.0003), (back-.0003, 1.5, zh), white)]
    ys = (seam+.0015, .1345, .590, 1.045, 1.4995)
    parts += [_panel_door(f'upper_door_{i}', xf, a, b-.003, zb, zh, .0192, white) for i, (a, b) in enumerate(zip(ys, ys[1:]))]
    parts += [_pull(f'upper_bar_{i}', ((xf-.0002, y, zb+.045), (xf-.0002, y, zb+.155)), (-.0303, 0, 0), steel,
                    .0045) for i, y in enumerate((seam+.040, .590-.045, .590+.040, 1.4995-.045))]
    t, c, d = .018, (xf+.0195, end+.0005), seam-.0003
    parts += [K.box('case_bottom', (c[0], c[1], zb+.0003), (back-.0003, d, zb+t), white),
              K.box('case_top', (c[0], c[1], zh-t), (back-.0003, d, zh), white),
              K.box('case_back', (back-.0123, c[1]+t+.0003, zb+t+.0003), (back-.0003, d-t-.0003, zh-t-.0003), inner),
              K.box('case_right', (c[0], c[1], zb+t+.0003), (back-.0003, c[1]+t, zh-t-.0003), inner),
              K.box('case_left', (c[0], d-t, zb+t+.0003), (back-.0003, d, zh-t-.0003), inner),
              K.box('case_shelf', (c[0]+.02, c[1]+t+.0003, .82), (back-.0126, d-t-.0003, .838), inner)]
    hx, hy = .7950, -.7700
    a = degrees(atan2(-.468-hy, .4435-hx))-90
    leaf = [_panel_door('upper_leaf', 0, .004, hypot(.4435-hx, -.468-hy), zb, zh, .0192, white),
            _pull('upper_leaf_bar', ((-.0002, .423, zb+.045), (-.0002, .423, zb+.155)), (-.0303, 0, 0), steel, .0045)]
    parts += [K.move(K.move(o, (-.0192, 0, 0)), (hx, hy, 0), (0, 0, a)) for o in leaf]
    parts += [K.box('outlet', (back-.0055, -.500, .150), (back-.0003, -.425, .270), K.material('candy_outlet', (.84, .84, .80), .4), .002, 1)]
    parts += [K.box(f'socket_{i}', (back-.0062, -.477, z), (back-.0056, -.448, z+.030),
                    K.material('candy_socket', (.70, .70, .67), .4)) for i, z in enumerate((.172, .218))]
    # The room.
    X, Y1 = -2.3, left+.02
    floor = K.box('floor', (X-.1, end-.1, ground-.08), (back+.1, 3.0, ground),
                  K.material('candy_floor', rough=.45, image=_planks(K.TEX/'candy_floor.jpg')))
    K.box_uv(floor, 1.1)
    ceil = K.material('candy_ceiling', (.84, .84, .82), .9)
    parts += [floor, K.box('wall_back', (back, end-.1, ground), (back+.1, 3.0, h), wall),
              K.box('wall_right', (X, end-.1, ground), (back-.0003, end, h), side_wall),
              K.box('wall_far', (X-.1, end-.1, ground), (X-.0003, 3.0, h), side_wall),
              K.box('wall_left', (X, 3.0003, ground), (back+.1, 3.1, h), side_wall), K.box('ceiling', (X-.1, end-.1, h+.0003), (back+.1, 3.1, h+.08), ceil)]
    parts.append(K.box('skirting', (X+.001, end+.0003, ground+.0003), (.485, end+.006, ground+.10), dark))
    p = K.box('posters', (-1.05, end+.0003, .02), (.42, end+.0030, .98), K.material('candy_posters', rough=.7, image=_posters(K.TEX/'candy_posters.png')))
    K.fit_uv(p, (-1.05, .02), (.42, .98), (0, 2), flip=True)
    parts.append(p)
    lamp = K.material('candy_lamp', (1., .985, .95), .5, emit=14.)
    parts += [K.box(f'lamp_{i}', (*lo, h-.030), (*hi, h-.0005),
                    lamp) for i, (lo, hi) in enumerate((((-.35, -.30), (.25, .90)), ((-1.7, -.30), (-1.1, .90)), ((-.35, 1.5), (.25, 2.7))))]
    # The door that opens. It turns about an upright line 2 cm in front of it, found from the hand's circle and from where its free corner is, shut and open (hidden hinges).
    hinge = (.4810, -.7405)
    door = K.join(_panel_door('door', front, -.7410, seam-.0015, low, zt, .0192, white),
                  _pull('door_bar', ((front+.004, -.358, -.1955), (front+.004, -.358, -.0886)), (-.0345, 0, 0), steel, .0045))
    K.move(door, (-hinge[0], -hinge[1], 0))
    return parts+[door], dict(door=K.hinged(door, (*hinge, 0), (0., 1.75)))


@K.model
def candy_stand(right=-.318, ground=-.836):
    """lab_stand (the arm's black table) with its right edge where the wrist camera sees it in May 2023."""
    top = K.material('stand_black', (.030, .032, .036), .38)
    parts = [o for o in lab_stand() if o.name != 'table' and not o.name.startswith('stand_leg')]
    parts.append(K.extrude('table', K.rounded_rect((-.62, right), (.191, .312), .040), -.045, -.0142, top, .003, 2))
    return parts+[K.box(f'stand_leg_{i}', (x, y, ground), (x+.05, y+.05, -.0452), top, .003,
                        1) for i, (x, y) in enumerate(((-.60, right+.02), (.11, right+.02), (-.60, .24), (.11, .23)))]


def _cover(path):
    """A dark blue textbook cover with a big orange picture."""
    n = 512
    y, x = np.mgrid[0:n, 0:n]/n
    a = np.clip(1.6*(T._noise(n, n, (6, 6), 4)-.25), 0, 1)[..., None]*(np.exp(-((x-.45)/.35)**2-((y-.55)/.30)**2)[..., None])
    return T._save(path, np.clip(np.array([.10, .13, .19])*(1-a)+np.array([.75, .42, .12])*a, 0, 1))


@K.model
def office_things():
    """What lies on the counter of candy_office (same frame) and stays there: a textbook, a teal box, a red pen, a black box of clips, an olive stapler, papers."""
    m = lambda name, rgb, rough=.5: K.material('candy_'+name, rgb, rough)
    up, paper, teal, ink = .0003, m('paper', (.84, .82, .76), .8), m('teal', (.05, .50, .45)), m('ink', (.03, .03, .035), .35)
    cover = K.material('candy_cover', rough=.35, image=_cover(K.TEX/'candy_cover.png'))
    book = K.box('book', (-.125, -.092, up), (.125, .092, .045), cover, .001, 1)
    K.fit_uv(book, (-.125, -.092), (.125, .092))
    K.cut(book, K.box('gap', (-.2, -.2, .0035), (.2, .080, .0415), cover))
    parts = [K.move(o, (.738, .247, 0), (0, 0, -8.5)) for o in (book, K.box('pages', (-.121, -.088, .0038), (.121, .0797, .0412), paper))]
    box = K.box('teal_box', (-.040, -.037, up), (.040, .037, .052), teal, .001, 1)
    K.paint(box, m('mint', (.72, .82, .78)), lambda c, n: n.z > .5)
    parts.append(K.move(box, (.600, .440, 0), (0, 0, 12)))
    pen = K.revolve('red_pen', [(0, 0), (.0012, 0), (.0050, .012), (.0055, .03), (.0055, .118), (.004, .132), (0, .132)],
                    m('pen_red', (.28, .03, .04), .35), 20)
    parts.append(K.move(pen, (.5228, .1509, .0058), (0, 90, -10.6)))
    clips = K.box('clip_box', (-.034, -.055, up), (.034, .055, .034), ink, .001, 1)
    parts.append(K.move(clips, (.678, -.322, 0), (0, 0, 17)))
    parts += [K.move(K.box('stapler_foot', (-.10, -.019, up), (.10, .019, .012), m('olive_dark', (.20, .21, .14)), .002, 1), (.93, .405, 0), (0, 0, -25)),
              K.move(K.box('stapler', (-.09, -.017, .0123), (.10, .017, .050), m('olive', (.45, .48, .27)), .008, 2), (.93, .405, 0), (0, 0, -25))]
    parts += [K.move(K.box(f'sheet_{i}', (-.14, -.107, up+.0012*i), (.14, .107, up+.0012*i+.0009), paper if i % 2 else m('print', (.62, .45, .33), .6)),
                     (.80+.02*i, .66-.03*i, 0), (0, 0, 20-14*i)) for i in range(4)]
    return parts


def _notice(path):
    """The blue notice on the front of the dish rack."""
    im = Image.new('RGB', (560, 400), (96, 176, 206))
    d = ImageDraw.Draw(im)
    r = np.random.default_rng(3)
    d.text((280, 60), 'ATTENTION', fill=(20, 40, 60), font=ImageFont.load_default(64), anchor='mm')
    for k in range(4):
        d.line([(30, 115+k*20), (300+int(200*r.random()), 115+k*20)], fill=(40, 80, 110), width=5)
    for x in (110, 330):
        d.ellipse([x, 215, x+130, 300], outline=(30, 60, 90), width=6)
        d.line([(x-20, 320), (x+140, 330)], fill=(40, 80, 110), width=5)
    im.save(path)
    return path


def _square_bar(name, ends, out, mat, a=.0127):
    """A handle of square bar, bent sharply: from one foot to the other, its middle standing `out` (3-vector) off the feet. Mesh points every 4.8 mm where jaws take it."""
    p, q, o = (np.array(v, float) for v in (*ends, out))
    d, n = (q-p)/np.linalg.norm(q-p), o/np.linalg.norm(o)
    s, h = np.cross(d, n), a/2
    m = round((np.linalg.norm(q-p)-2*h)/.0048)
    # The bar along the front as one body with its feet, cut out of a U-shaped outline in the plane of d and n.
    L = np.linalg.norm(q-p)/2
    c = (p+q)/2
    t = np.linalg.norm(o)
    inner = [((-L+h)+(2*L-2*h)*k/m, t-h) for k in range(m+1)]
    outer = [(x, t+h) for x, _ in inner]
    face = [(-L-h, 0), (-L+h, 0), *inner, (L-h, 0), (L+h, 0), (L+h, t+h-.0008), (L+h-.0008, t+h), *outer[::-1], (-L-h+.0008, t+h), (-L-h, t+h-.0008)]
    across = [-h, -h/3, h/3, h]
    return K.loft(name, [[tuple(c+d*u+n*v+s*w) for u, v in face] for w in across], mat)


@K.model
def candy_sink_kitchen(ground=-.9025, h=1.56):
    """White office kitchen row, seen from the doors under its sink: counter (its top is z = 0) with a long steel sink and a tap, two doors below the sink, of which the right one opens (`door`, 0 shut), on their left drawers and
    a black oven, on their right a dishwasher and drawers up to a side wall; paper towels, soap, wall cabinets, the room. x points to the wall behind the counter; origin: on the doors' outside (x = 0) between the two doors."""
    white, inner = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_oakside', (.50, .30, .15), .6)
    stone = K.material('candy_counter', (.76, .77, .74), .35)
    wall, steel = K.material('candy_wall_cool', (.80, .82, .80), .9), K.material('candy_brushed', (.56, .56, .54), .30, .9)
    chrome = K.material('candy_chrome', (.72, .72, .72), .15, .95)
    bar_, dark = K.material('candy_nickel', (.46, .45, .42), .38, .8), K.material('candy_dark', (.06, .06, .06), .6)
    black = K.material('candy_black', (.03, .03, .032), .5)
    grey = K.material('candy_partition', (.26, .27, .27), .6)
    edge, back, right, left, low, zt, th = -.030, .597, -1.700, 1.730, -.785, -.0440, .0190
    parts = []
    # Counter with the sink's hole, splash, sink, tap.
    top = K.box('counter', (edge, right+.0003, -.038), (back-.0003, left-.0003, 0), stone, .002, 2)
    x0, x1, y0, y1 = .080, .474, -.338, .335
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .055, 8), -.1, .1, stone))
    ring = lambda d, z, r=.057: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts += [top, K.loft('sink', [ring(.030, -.2116, .030), ring(-.0038, -.190), ring(-.0058, -.0395), ring(-.020, -.0395),
                                   ring(-.020, -.0385), ring(-.0035, -.0385), ring(-.002, -.19, .055),
                                   ring(.032, -.210, .030)], steel)]
    parts += [K.box('splash', (.579, right+.0003, .0003), (back-.0003, left-.0003, .155), stone, .002, 1),
              K.box('splash_side', (edge, right+.0003, .0003), (.5787, right+.018, .155), stone, .002, 1)]
    parts.append(K.move(K.revolve('drain', [(0, 0), (.040, 0), (.042, .002), (.030, .0025), (.026, .0008), (0, .0008)], chrome, 32), (.300, .050, -.2097)))
    column = K.join(K.revolve('tap', [(0, 0), (.027, 0), (.027, .150), (.024, .160), (.024, .172), (0, .174)], chrome,
                              32), K.sweep('spout',
                              K.smooth([(-.010, .006, .095), (-.09, .055, .120), (-.17, .104, .140), (-.205, .126, .146), (-.212, .131, .120)], 5),
                              K.circle(.015, 14), chrome, (0, 0, 1)))
    lever = K.sweep('tap_lever', [(.0, 0, .180), (.03, -.05, .188), (.045, -.10, .192)], K.circle(.0075, 10), chrome, (0, 0, 1))
    parts += [K.move(column, (.528, -.004, .0004)), K.move(lever, (.528, -.004, .0074)),
              K.move(K.revolve('air_gap', [(0, 0), (.029, 0), (.029, .004), (.024, .008), (.024, .062), (0, .066)], chrome, 32), (.530, -.210, .0004))]
    # Below the counter.
    xb, f = .0205, lambda name, a, b, z0, z1: _panel_door(name, 0, a, b, z0, z1, th, white)
    up = lambda name, a, b, x=xb, mat=white: K.box(name, (x, a, ground+.0003), (back-.002, b, -.0385), mat)
    parts += [up('board_right', -.4620, -.4440), up('board_left', .5165, .5345), up('board_2', .8245, .8425),
              up('board_3', 1.4540, 1.4720), up('board_4', -1.0650, -1.0470), up('board_end', right+.0005, right+.018)]
    parts += [K.box('cupboard_floor', (xb, -.4435, -.788), (back-.0205, .5160, -.770), inner),
              K.box('cupboard_back', (back-.020, -.4435, ground+.0003), (back-.0025, .5160, -.0388), inner),
              K.box('cupboard_side', (xb+.004, -.4436, -.7695), (back-.0208, -.4405, -.0390), inner),
              K.box('rail', (xb, -.4400, -.0900), (xb+.018, .5160, -.0400), white)]
    parts += [K.box(f'toe_{i}', (.075, a, ground+.0003), (.090, b, -.7885),
                    white) for i, (a, b) in enumerate(((-.4435, .5160), (.5350, .8240), (.8430, 1.4535), (1.0*right+.0185, -1.0655)))]
    pull = lambda name, y, z, w=.1175: _square_bar(name, ((-.0002, y-w, z), (-.0002, y+w, z)), (-.0223, 0, 0), bar_)
    parts += [f('door_left', .0015, .5240, low, zt), _square_bar('bar_left', ((-.0002, .0515, -.3137), (-.0002, .0515, -.0864)), (-.0223, 0, 0), bar_)]
    for i, (a, b) in enumerate(((zt-.160, zt), (-.462, zt-.163), (low, -.465))):
        parts += [f(f'drawer_{i}', .5270, .8320, a, b), pull(f'pull_{i}', .6795, b-.064)]
        parts += [f(f'drawer_far_{i}', right+.0185, -1.0500, a, b), pull(f'pull_far_{i}', -1.375, b-.064)]
    parts += [K.box('oven', (-.010, .8435, -.420), (.52, 1.4530, zt), black, .004, 2), K.sweep('oven_grip',
                    K.smooth([(-.0102, .93, -.085), (-.05, .95, -.085), (-.055, 1.15, -.085), (-.05, 1.35, -.085), (-.0102, 1.37, -.085)], 5),
                    K.circle(.009, 12), bar_, (0, 0, 1)),
              f('oven_drawer', .8350, 1.4700, low, -.424), pull('oven_pull', 1.150, -.480), f('front_end', 1.4735, left-.001, low, zt)]
    parts += [K.box('dishwasher', (-.012, -1.0460, low), (.55, -.4650, zt), steel, .004, 2),
              K.sweep('dishwasher_grip', K.smooth([(-.0122, -.505, -.085), (-.050, -.515, -.083), (-.072, -.63, -.082),
                      (-.078, -.755, -.082), (-.072, -.88, -.082), (-.050, -.995, -.083),
                      (-.0122, -1.005, -.085)], 5), K.circle(.012, 12), chrome, (0, 0, 1))]
    # Inside: the waste pipe, a wooden box, white bags.
    pipe, bag = K.material('candy_pipe', (.80, .80, .78), .4), K.material('candy_bag', (.80, .80, .78), .7)
    parts += [K.sweep('pipe',
                      K.smooth([(.300, .050, -.2125), (.300, .050, -.42), (.33, .05, -.50), (.40, .05, -.47), (.50, .05, -.45), (.570, .05, -.45)], 5),
                      K.circle(.022, 14), pipe, (0, 1, 0)), K.box('crate', (.16, -.400, -.7697), (.46, -.120, -.560),
                      K.material('candy_crate', (.55, .35, .18), .7), .003, 1)]
    for i, (x, y, z, r) in enumerate(((.25, -.29, -.470, .085), (.36, -.21, -.485, .070), (.24, .16, -.680, .085))):
        o = K.revolve(f'bag_{i}', [(r*sin(pi*k/10), -r*cos(pi*k/10)) for k in range(11)], bag, 12)
        parts.append(K.move(o, (x, y, z), (20*i, 15, 30*i)))
    # On the wall: paper towels, two black soap dispensers, sockets, cabinets.
    parts += [K.box('towels', (.366, .170, .385), (back-.0003, .585, .800), steel, .012, 3),
              K.box('towels_foot', (.360, .166, .355), (back-.0003, .589, .3847), black, .008, 2),
              K.box('towel', (.45, .26, .290), (.4515, .46, .3547), K.material('candy_sheet', (.88, .88, .86), .8))]
    parts += [K.box(f'soap_{i}', (.500, y, .300), (back-.0003, y+.115, .60), black, .015, 3) for i, y in enumerate((-.330, -1.18))]
    sock = K.material('candy_outlet', (.84, .84, .80), .4)
    parts += [K.box(f'outlet_{i}', (back-.0055, y, .245), (back-.0003, y+.075, .365), sock, .002, 1) for i, y in enumerate((.650, -.62))]
    parts.append(K.box('plug', (back-.035, .672, .290), (back-.0058, .702, .325), black, .004, 2))
    parts.append(K.sweep('cable', K.smooth([(.5700, .687, .2875), (.573, .700, .235), (.573, .76, .206), (.573, .90, .202),
            (.572, 1.005, .200), (.569, 1.050, .10), (.569, 1.06, .0055),
            (.569, 1.10, .0045)], 6), K.circle(.0040, 8), black, (1, 0, 0)))
    for i, (a, b, z) in enumerate(((.62, left-.001, .430), (right+.001, -1.02, .470))):
        parts.append(K.box(f'upper_{i}', (.2700, a, z), (back-.0003, b, 1.30), white, .001, 1))
        n = max(1, round((b-a)/.36))
        for j in range(n):
            u, v = a+(b-a)*j/n, a+(b-a)*(j+1)/n
            parts += [_panel_door(f'upper_{i}_door_{j}', .2503, u+.0015, v-.0015, z, 1.30, .0192,
                                  white), _square_bar(f'upper_{i}_bar_{j}',
                                  ((.2501, (v-.05 if j % 2 == 0 else u+.05), z+.045), (.2501, (v-.05 if j % 2 == 0 else u+.05), z+.270)),
                                  (-.0223, 0, 0), bar_)]
    # The room.
    X, Y = -2.4, 3.0
    fl = K.material('candy_lino', (.66, .62, .46), .35)
    parts += [K.box('floor', (X-.1, right-.1, ground-.08), (back+.1, Y+.1, ground), fl),
              K.box('wall_back', (back, right-.1, ground), (back+.1, Y+.1, h), wall),
              K.box('wall_right', (X, right-.1, ground), (back-.0003, right, h), wall),
              K.box('wall_far', (X-.1, right-.1, ground), (X-.0003, Y+.1, h), wall),
              K.box('wall_left', (X, Y, ground), (back-.0003, Y+.1, h), wall),
              K.box('ceiling', (X-.1, right-.1, h+.0003), (back+.1, Y+.1, h+.08), K.material('candy_ceiling', (.84, .84, .82), .9)),
              K.box('partition', (-.060, left, ground+.0003), (back-.0003, left+.075, h-.0003), grey),
              K.box('skirting', (X+.001, right+.0003, ground+.0003), (.070, right+.008, ground+.10), dark)]
    p = K.box('posters', (-1.35, right+.0003, .22), (.12, right+.0030, 1.18),
              K.material('candy_posters', rough=.7, image=_posters(K.TEX/'candy_posters.png')))
    K.fit_uv(p, (-1.35, .22), (.12, 1.18), (0, 2), flip=True)
    parts.append(p)
    p = K.box('posters_left', (-1.5, Y-.0033, .10), (-.35, Y-.0003, .90),
              K.material('candy_posters', rough=.7))
    K.fit_uv(p, (-1.5, .10), (-.35, .90), (0, 2))
    parts.append(p)
    lamp = K.material('candy_lamp', (1., .985, .95), .5, emit=14.)
    parts += [K.box(f'lamp_{i}', (*lo, h-.030), (*hi, h-.0005),
                    lamp) for i, (lo, hi) in enumerate((((-.75, -.60), (-.15, .60)), ((-1.95, -.60), (-1.35, .60)), ((-.75, 1.5), (-.15, 2.7))))]
    # The door that opens. The hinge is a hidden one: it turns the door about a line at its right edge, found from the hand's circle.
    hinge = (-.0020, -.4400)
    door = K.join(_panel_door('door', 0, -.4435, -.0015, low, zt, th, white),
                  _square_bar('door_bar', ((.004, -.0515, -.3137), (.004, -.0515, -.0864)), (-.0265, 0, 0), bar_))
    K.move(door, (-hinge[0], -hinge[1], 0))
    return parts+[door], dict(door=K.hinged(door, (*hinge, 0), (0., 1.75)))


@K.model
def candy_sink_things():
    """What stands on the counter of candy_sink_kitchen (same frame) and stays there: a wire dish rack with a white front, plates and a glass bowl, a bottle of soap, a sponge, two steel jugs, tools, a box of foil, a cardboard box, a blue tub."""
    m = lambda name, rgb, rough=.5, metal=0.: K.material('candy_'+name, rgb, rough, metal)
    up, plastic, wire, china = .0003, m('rack_white', (.88, .88, .87), .35), m('wire', (.86, .86, .85), .35), m('china', (.86, .86, .84), .25)
    steel, black = m('jug', (.60, .60, .60), .25, .9), m('ink', (.03, .03, .035), .35)
    parts = [K.move(K.box('rack_front', (-.006, -.290, .030), (.006, .290, .137), plastic, .002, 2), (.1465, .707, 0), (0, 0, 2.2))]
    note = K.box('notice', (-.0072, .035, .045), (-.0063, .150, .125),
                 K.material('candy_notice', rough=.5, image=_notice(K.TEX/'candy_notice.png')))
    K.fit_uv(note,
                 (.035, .045), (.150, .125), (1, 2), flip=True)
    parts.append(K.move(note, (.1465, .707, 0), (0, 0, 2.2)))
    r = .0018
    for i, y in enumerate(np.linspace(.440, .980, 19)):   # wires: down from the front, along the bottom, up at the back
        parts.append(K.sweep(f'wire_{i}', K.smooth([(.175, y, .110), (.177, y, .030), (.190, y, .0125), (.36, y, .0125),
                (.550, y, .0125), (.565, y, .030), (.572, y, .186)], 3), K.circle(r, 6), wire, (0, 1, 0)))
    loop = lambda z, d: K.smooth([(.172-d, .432-d, z), (.572+d, .432-d, z+(.186-.110 if z > .1 else 0)),
                                  (.572+d, .988+d, z+(.186-.110 if z > .1 else 0)), (.172-d, .988+d, z)], 1, True)
    for j, z in enumerate((.1135, .060)):
        q = loop(z, .003)
        parts += [K.sweep(f'rail_{j}_{k}', [a, b], K.circle(r, 6), wire, (0, 0, 1)) for k, (a, b) in enumerate(((q[0], q[1]), (q[2], q[3])))]
    parts += [K.sweep(f'foot_{i}', [(.24, y, .0040), (.50, y, .0040)], K.circle(.0036, 6), wire, (0, 0, 1)) for i, y in enumerate((.50, .92))]
    plate = [(0, 0), (.070, 0), (.125, .017), (.124, .0195), (.070, .003), (0, .003)]
    parts += [K.move(K.revolve(f'plate_{i}', plate, china, 56), (.375, .590+.004*i, .0165+.0155*i)) for i in range(5)]
    parts.append(K.move(K.revolve('glass_bowl', [(0, 0), (.050, 0), (.085, .075), (.082, .075), (.048, .004), (0, .004)],
                                  m('glass', (.55, .60, .58), .1), 48), (.380, .860, .0165)))
    parts.append(K.move(K.revolve('lid', [(0, 0), (.045, 0), (.045, .03), (0, .032)], m('lid', (.62, .10, .05)), 32), (.500, .760, .0165)))
    tub = K.loft('clear_tub', [[(x, y, z) for x, y in K.rounded_rect((-a, -c), (a, c), .012, 4)] for a, c, z in ((.055, .038, 0),
            (.066, .050, .110), (.0645, .0485, .110), (.0535, .0365, .0015))], m('clear', (.62, .65, .63), .2))
    parts.append(K.move(tub, (.215, .185, -.2090), (0, 0, 20)))
    b = K.revolve('soap_bottle', [(0, 0), (.032, 0), (.034, .004), (.034, .130), (.020, .160), (.020, .190), (0, .191)],
                  m('soap', (.55, .66, .68), .3), 32)
    K.paint(b, m('soap_cap', (.80, .82, .05)), lambda c, n: c.z > .1605)
    K.paint(b, m('soap_label', (.15, .22, .50)), lambda c, n: c.z < .1295 and c.x*n.x+c.y*n.y > 0)
    parts.append(K.move(b, (.535, .106, up)))
    parts.append(K.box('sponge', (.480, -.330, up), (.550, -.245, .030), m('sponge', (.06, .16, .48), .9), .004, 2))
    for i, (x, y, top) in enumerate(((.470, -.497, (.03, .03, .035)), (.500, -1.262, (.60, .20, .06)))):
        j = K.revolve(f'jug_{i}',
                      [(0, 0), (.066, 0), (.068, .004), (.068, .105), (.045, .150), (.045, .185), (.030, .200), (0, .202)],
                      steel, 48)
        K.paint(j, m(f'jug_top_{i}', top), lambda c,
                      n: c.z > .1501)
        parts.append(K.move(j, (x, y, up)))
        if i == 0:
            parts.append(K.move(K.sweep('jug_grip',
                                        K.smooth([(.048, 0, .175), (.085, 0, .178), (.112, 0, .165), (.110, 0, .10), (.100, 0, .06)], 5),
                                        K.circle(.009, 10), black, (0, 1, 0)), (x, y, up), (0, 0, -75)))
    parts.append(K.box('cloth_yellow', (.42, -.72, up), (.50, -.62, .008), m('yellow', (.78, .68, .10), .9), .003, 1))
    parts += [K.move(K.box('foil', (-.03, -.15, up), (.03, .15, .052), m('foil', (.12, .22, .60), .3), .001, 1), (.12, -1.42, 0), (0, 0, 12)),
              K.move(K.box('foil_2', (-.10, -.14, up), (.10, .14, .060), m('box_dark', (.10, .10, .11)), .002, 1), (.32, -1.50, 0), (0, 0, 5))]
    parts += [K.move(K.box(f'tool_{i}', (-.012, -.09, up), (.012, .09, .020), m('orange', (.75, .24, .05)), .005, 2),
                     (x, y, 0), (0, 0, a)) for i, (x, y, a) in enumerate(((.17, -.98, 35), (.12, -1.17, 60)))]
    parts += [K.box('carton', (.155, 1.075, up), (.560, 1.40, .150), m('carton_white', (.78, .78, .75),
                               .8), .001, 1), K.move(K.revolve('nut_jar',
                               [(0, 0), (.040, 0), (.040, .10), (.032, .112), (.032, .135), (0, .136)],
                               m('peanut', (.55, .33, .10), .4), 32), (.30, 1.18, .1505))]
    t = K.revolve('tub', [(0, 0), (.055, 0), (.066, .110), (.069, .112), (.069, .128), (0, .130)],
                  m('tub', (.05, .12, .52), .4), 40)
    parts.append(K.move(t, (.055, 1.13, up)))
    return parts


def _marble(path):
    """Nearly black stone with pale smoky veins and white specks."""
    n = 1536
    y, x = np.mgrid[0:n, 0:n]/n
    warp, fine = T._noise(n, n, (4, 3), 6), T._noise(n, n, (24, 18), 5)
    a = np.abs(np.sin(2*pi*(2*x+3*y+6.5*warp+.5*fine)))
    vein = np.clip(1-5*a, 0, 1)**.7*np.clip(2.6*(T._noise(n, n, (7, 9), 5)-.42), 0, 1)
    smoke = np.clip(1-1.6*np.abs(np.sin(2*pi*(1*x+1*y+4.5*warp+.8*fine))), 0, 1)*np.clip(1.6*(T._noise(n, n, (10, 14), 6)-.35), 0, 1)
    rgb = T._mix([.055, .055, .060], [.42, .41, .40], np.clip(.38*smoke+.9*vein, 0, 1))
    r = np.random.default_rng(7)
    for v, u in r.integers(0, n-2, (900, 2)):
        rgb[v:v+2, u:u+2] = .62
    return T._save(path, np.clip(rgb, 0, 1))


@K.model
def turquoise_party_cup(r=.0480, foot=.0287, height=.1145, wall=.0024, bead=.0050):
    """Turquoise party cup, white inside and on its rolled rim, which is `bead` thick; mesh points every 4 mm where jaws take it."""
    blue, white = K.material('candy_cup_blue', (.02, .47, .58), .35), K.material('candy_cup_white', (.86, .90, .91), .35)
    top = r-.0030                                        # outside below the bead
    side = [(foot+(top-foot)*k/24, .0015+(height-.0065-.0015)*k/24) for k in range(25)]
    inner = [(a-wall, b) for a, b in side if b > .008]
    rim = [(r-.0006, height-.0056), (r, height-.0040), (r, height-.0018), (r-.0012, height-.0003), (r-.0025, height),
           (r-bead+.0010, height-.0003), (r-bead, height-.0015)]
    cup = K.revolve('candy_cup',
                    [(0, .0020), (foot-.0050, .0020), (foot-.0035, 0), (foot-.0010, 0)]+side+rim+inner[::-1]+[(foot-.0035, .0052), (0, .0052)],
                    blue, 72)
    K.paint(cup, white, lambda c, n: c.z > height-.0062 or (c.z > .003 and c.x*n.x+c.y*n.y < 0) or (n.z > .5 and c.z > .003))
    return [cup]


@K.model
def candy_bowl(r=.0830, height=.065, foot=.040, wall=.0030):
    """Round bowl of pale green plastic with a heap of wrapped sweets that stays in it."""
    green = K.material('candy_bowl', (.33, .62, .54), .35)
    out = K.smooth([(foot, .0008), (.060, .010), (.0745, .030), (.0805, .050), (r, height-.0008)], 5)
    inn = K.smooth([(0, .0036), (.020, .0036), (.040, .0050), (.0580, .0130), (.0715, .0310), (.0775, .050), (r-wall, height-.0008)], 5)
    b = K.revolve('candy_bowl', [(0, .0010), (foot-.004, .0010),
                                 (foot-.0025, 0)]+[tuple(p) for p in out]+[(r-wall/2, height)]+[tuple(p) for p in inn[::-1]][:-1]+[(0, .0036)], green, 72)
    parts, rng = [b], np.random.default_rng(4)
    paper = [K.material('candy_sweet_white', (.86, .86, .82), .5), K.material('candy_sweet_green', (.16, .46, .10), .4),
             K.material('candy_sweet_brown', (.30, .10, .05), .4)]
    for i in range(15):
        a, d = 2.4*i, .0095*i**.5
        z = .0050+(.013 if i < 5 else 0)
        o = K.box(f'sweet_{i}', (-.011, -.008, 0), (.011, .008, .012), paper[int(rng.integers(3)) if i % 2 else 0], .003, 2)
        parts.append(K.move(o, (d*cos(a), d*sin(a), z+.0003+i*1e-5), (0, 0, 57*i)))
    return parts


@K.model
def foil_tray(size=(.500, .300), foot=(.440, .240), height=.066, wall=.0016):
    """Deep tray of aluminium foil with grooved walls and a rolled rim; in it two books, a purple and a black one with an orange edge, and a small box. x along its long side."""
    foil = K.material('candy_foil_shine', (.66, .66, .66), .32, .95)
    n = 176

    def ring(t, d, z, groove=0.):
        x, y = [(f+(s-f)*t)/2-d for f, s in zip(foot, size)]
        base = K.subdivide(K.rounded_rect((-x, -y), (x, y), .040, 8), .008)
        c = np.array(base)
        q = np.r_[0, np.cumsum(np.hypot(*(np.roll(c, -1, 0)-c).T))]
        c = np.r_[c, c[:1]]
        s = np.arange(n)*q[-1]/n
        p = np.stack([np.interp(s, q, c[:, k]) for k in (0, 1)], 1)
        f = 1-groove*(np.arange(n) % 2)[:, None]/np.linalg.norm(p, axis=1, keepdims=True)
        return [(a, b_, z) for a, b_ in p*f]
    tray = K.loft('foil_tray', [ring(0, .002, 0), ring(.06, 0, .004, .002), ring(.90, 0, height-.006, .002),
                                ring(1, -.0060, height-.0045), ring(1, -.0060, height), ring(1, .001, height),
                                ring(.90, wall+.0022, height-.006, .002), ring(.06, wall+.0022, .006, .002),
                                ring(0, .008, .0030)], foil)
    purple, black = K.material('candy_book_purple', (.23, .19, .52), .4), K.material('candy_book_black', (.045, .035, .035), .4)
    paper, orange = K.material('candy_paper', (.84, .82, .76), .8), K.material('candy_book_orange', (.85, .20, .02), .4)
    parts = [tray]
    for name, lo, hi, z, mat in (('a', (-.010, -.105), (.190, .100), .0065, purple), ('b', (-.165, -.108), (.045, .108), .0260, black)):
        h = .019 if name == 'a' else .027
        parts += [K.box(f'cover_{name}', (*lo, z), (*hi, z+h), mat, .0008, 1)]
        K.cut(parts[-1], K.box('gap', (lo[0]-.01, lo[1]+.003, z+.0015), (hi[0]-.004, hi[1]+.01, z+h-.0015), mat))
        parts.append(K.box(f'pages_{name}', (lo[0]+.003, lo[1]+.0040, z+.0018), (hi[0]-.0045, hi[1]-.003, z+h-.0018), paper))
    parts.append(K.box('stripe', (-.1640, .0795, .0532), (.0440, .1070, .0536), orange))
    for i, (x0, y0, x1, y1, m) in enumerate(((-.125, -.040, .010, -.020, orange), (-.110, -.062, -.020, -.052, paper),
            (-.140, .000, -.080, .040, K.material('candy_grey_print', (.45, .45, .45), .5)))):
        parts.append(K.box(f'print_{i}', (x0, y0, .0532), (x1, y1, .0535), m))
    parts.append(K.box('print_ssi', (.080, -.020, .0257), (.150, -.008, .0260), paper))
    return parts


@K.model
def marble_counter(ground=-.804, h=1.62):
    """Office kitchen with a nearly black stone counter (its top is z = 0) that ends on the right, white fronts below it and a long white wall cabinet with a painted sunflower above. x points to the wall, y along it.
    Origin: the counter's front corner on its right end."""
    white, wall = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_wall_grey', (.52, .53, .51), .9)
    steel, black = K.material('candy_steel', (.55, .55, .54), .3, .9), K.material('candy_black', (.03, .03, .032), .5)
    stone = K.material('candy_marble', rough=.30, image=_marble(K.TEX/'candy_marble.jpg'))
    back, left = .612, 2.60
    parts = [K.box('counter', (0, 0, -.038), (back-.0003, left-.0003, 0), stone, .002, 2),
             K.box('splash', (back-.0203, 0, .0003), (back-.0003, left-.0003, .088), stone, .0015, 1)]
    for p in parts:
        K.box_uv(p, .9)
    # Fronts below: two drawers over two doors, and the same again.
    parts += [K.box('carcase', (.0425, .012, ground+.10), (back-.002, left-.0005, -.0385), white),
              K.box('toe', (.09, .012, ground+.0003), (.105, left-.0005, ground+.0997), black)]
    for j in range(3):
        o = .82*j
        for i, (a, b) in enumerate(((.012, .402), (.405, .795))):
            parts += [_panel_door(f'drawer_{j}{i}', .0220, o+a, o+b, -.190, -.0420, .0200, white),
                      _panel_door(f'low_door_{j}{i}', .0220, o+a, o+b, ground+.10, -.193, .0200, white),
                      _pull(f'drawer_bar_{j}{i}', ((.0218, o+(a+b)/2-.05, -.095), (.0218, o+(a+b)/2+.05, -.095)), (-.0303, 0, 0), steel, .0045),
                      _pull(f'low_bar_{j}{i}',
                            ((.0218, o+(b-.03 if i == 0 else a+.03), -.330), (.0218, o+(b-.03 if i == 0 else a+.03), -.225)),
                            (-.0303, 0, 0), steel, .0045)]
    # Wall cabinet: doors 43 cm wide, bars at their lower corners, the flower.
    xf, zb, y0 = .279, .455, -.115
    parts.append(K.box('upper', (xf+.0195, y0, zb), (back-.0003, 2.4, 1.45), white, .001, 1))
    w = .43
    n = 5
    parts += [_panel_door(f'upper_door_{i}', xf, y0+w*i+.0015+.055, y0+w*(i+1)-.0015+.055, zb+.0003, 1.45, .0192, white) for i in range(n)]
    parts.append(_panel_door('upper_filler', xf, y0, y0+.0535, zb+.0003, 1.45, .0192, white))
    parts += [_pull(f'upper_bar_{i}',
                    ((xf-.0002, y0+.055+w*i+(w-.036 if i % 2 == 0 else .036), zb+.075), (xf-.0002, y0+.055+w*i+(w-.036 if i % 2 == 0 else .036), zb+.180)),
                    (-.0303, 0, 0), steel, .0045) for i in range(n)]
    parts.append(K.move(K.revolve('lock', [(0, 0), (.010, 0), (.010, .003), (0, .003)], steel, 20), (xf-.0002, .315, zb+.225), (0, -90, 0)))
    leaf = K.material('candy_leaf', (.66, .55, .10), .6)
    core = K.material('candy_flower', (.16, .12, .06), .7)
    for i in range(11):
        a = 2*pi*i/11
        s = [(.075+.20*k/8, .034*sin(pi*k/8)**.8*(1-.25*k/8)) for k in range(9)]
        line = s+[(x, -y) for x, y in s[-2:0:-1]]
        pts = [(cos(a)*x-sin(a)*y, sin(a)*x+cos(a)*y) for x, y in line]
        o = K.extrude(f'petal_{i}', pts, 0, .0006,
                      leaf)
        o.data.transform(K.Matrix(((0, 0, 1, xf-.0008), (1, 0, 0, .130), (0, 1, 0, 1.06), (0, 0, 0, 1))))
        parts.append(o)
    parts.append(K.move(K.revolve('flower', [(0, 0), (.066, 0), (.066, .0008), (0, .0008)], core, 32), (xf-.0002, .130, 1.06), (0, -90, 0)))
    parts += [K.box('thermostat', (back-.022, .165, .175), (back-.0003, .245, .265), K.material('candy_thermo', (.72, .72, .74), .4), .004, 2),
              K.box('thermo_screen', (back-.0228, .185, .205), (back-.0222, .222, .235), black)]
    # Right of the counter: a green bin. Far on the left: a tablet, a cable, black machines.
    green, hole = K.material('candy_green', (.03, .33, .22), .45), K.material('candy_hole', (.01, .02, .02), .9)
    parts += [K.box('green_bin', (.015, -.330, ground+.0003), (.520, -.045, -.130), green, .025, 3)]
    parts += [K.move(K.revolve(f'bin_hole_{i}', [(0, 0), (.070, 0), (.070, .0010), (0, .0010)], hole, 32),
                     (x, -.185, -.1299)) for i, x in enumerate((.135, .390))]
    parts.append(K.box('bin_label', (.20, -.115, -.1299), (.33, -.075, -.1290), K.material('candy_sheet', (.88, .88, .86), .8)))
    parts += [K.move(K.box('tablet', (-.125, -.085, .0003), (.125, .085, .012), black, .003, 1), (.420, 1.080, 0),
                     (0, 0, 20)), K.move(K.box('tablet_label', (.060, -.080, .0123), (.080, .080, .0128), K.material('candy_sheet', (.88, .88, .86), .8)),
                     (.420, 1.080, 0), (0, 0, 20))]
    parts += [K.box('coffee_machine', (.220, 1.560, .0003), (.560, 1.830, .400), black, .015, 3),
              K.box('coffee_tray', (.100, 1.580, .0003), (.2197, 1.810, .050), steel, .005, 2),
              K.box('microwave', (.140, 1.920, .0003), (.560, 2.420, .300), black, .008, 2)]
    # The room.
    X, Y = -2.6, -2.8
    floor = K.box('floor', (X-.1, Y-.1, ground-.08), (back+.1, left+.1, ground),
                  K.material('candy_floor', rough=.45, image=_planks(K.TEX/'candy_floor.jpg')))
    K.box_uv(floor, 1.1)
    light = K.material('candy_wall', (.80, .80, .73), .9)
    parts += [floor, K.box('wall_back', (back, Y-.1, ground), (back+.1, left+.1, h), wall),
              K.box('wall_left', (X, left, ground), (back-.0003, left+.1, h), light),
              K.box('wall_right', (X, Y-.1, ground), (back-.0003, Y, h), light),
              K.box('wall_far', (X-.1, Y-.1, ground), (X-.0003, left+.1, h), light),
              K.box('ceiling', (X-.1, Y-.1, h+.0003), (back+.1, left+.1, h+.08), K.material('candy_ceiling', (.84, .84, .82), .9)),
              K.box('window', (-1.9, Y+.0003, .10), (-.30, Y+.012, 1.25), K.material('candy_window', (.90, .95, 1.), .4, emit=3.)),
              K.box('desk', (-1.7, Y+.06, -.12), (-.40, Y+.70, -.08), K.material('candy_desk', (.55, .57, .60), .5)),
              K.box('desk_foot', (-1.6, Y+.10, ground+.0003), (-.50, Y+.60, -.1203), black)]
    lamp = K.material('candy_lamp', (1., .985, .95), .5, emit=14.)
    parts += [K.box(f'lamp_{i}', (*lo, h-.030), (*hi, h-.0005),
                    lamp) for i, (lo, hi) in enumerate((((-.75, -.35), (-.15, .85)), ((-1.95, -.35), (-1.35, .85)), ((-.75, 1.4), (-.15, 2.5))))]
    return parts


def _fork_along(name, line, side, mat):
    """White plastic fork bent along `line` (its handle's end first): what lies at x on the straight fork lies at that length on the line. side: which way its width points."""
    ob = _fork(name, mat)
    line = np.array(line, float)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    far *= .165/far[-1]
    for v in ob.data.vertices:
        x = min(max(v.co.x, 0), .165)
        p = np.array([np.interp(x, far, line[:, k]) for k in range(3)])
        d = np.array([np.interp(x+.004, far, line[:, k])-np.interp(x-.004, far, line[:, k]) for k in range(3)])
        d /= np.linalg.norm(d)
        s = np.array(side, float)-np.dot(side, d)*d
        s /= np.linalg.norm(s)
        n = np.cross(d, s)
        flat = v.co.z-.010*sin(pi*min(max((v.co.x-.55*.165)/(.45*.165), 0), 1))**2           # the bow is in the line
        v.co = p+s*v.co.y+n*flat
    return ob


@K.model
def cutlery_rack(L=.2555, W=.0600, H=.1115, wall=.0032, div=.0030):
    """Black cutlery rack, open on top, longer than wide (x), slits in the long walls, two dividers up to just below the rim (x = -.042: the one that is gripped, and .031), a ledge and a foot on the
    -y side. In it, fixed: a pink soap dish at the +x end and two white forks. Mesh points every 4 mm on the dividers. Origin: middle of the bottom. Sizes from both room cameras and the wrist's."""
    black, shine = K.material('candy_rack', (.030, .031, .033), .45), K.material('candy_rack_shine', (.022, .022, .024), .25)
    pink, white = K.material('candy_dish', (.80, .60, .60), .4), K.material('candy_fork', (.84, .84, .87), .35)

    def ring(d, z):
        n = K.subdivide(K.rounded_rect((-L/2, -W/2), (L/2, W/2), .013, 6), .006)
        k = np.array([1-2*d/L, 1-2*d/W])
        return [(x*k[0], y*k[1], z) for x, y in n]
    lean = lambda z: .0040*(1-z/H)
    zs = (.03, .06, .080, .090, .100, .1055)
    outer = [ring(lean(0)+.002, 0), ring(lean(.002), .002)]+[ring(lean(z), z) for z in zs]+[ring(-.0008, .1075), ring(-.0008, H-.0010), ring(.0004, H)]
    inner = [ring(wall-.0012, H), ring(wall-.0004, H-.0010)]+[ring(lean(z)+wall-.0004, z) for z in zs[::-1]+(.003,)]
    body = K.loft('rack', outer+inner, black)
    for s in (1, -1):
        for i in range(19):
            x = -.0905+.0100*i
            if abs(x+.042) < .004 or abs(x-.031) < .004:
                continue
            lo, hi = (.038, .080) if s < 0 and -.072 < x < .060 else (.028, .098)
            body = K.cut(body, K.box('slit', (x-.0010, min(s*.020, s*.040), lo), (x+.0010, max(s*.020, s*.040), hi), black))
    parts = [body]
    for i, x in enumerate((-.042, .031)):
        half, top = W/2-wall-.0042, H-.0022
        parts.append(_board(f'divider_{i}', x, div, np.linspace(-half, half, 13), np.linspace(.0034, top, 28), black))
    parts += [K.box('ledge', (-.065, -W/2-.0052, .0880), (.053, -W/2-.0002, .0965), shine, .0015, 2),
              K.box('foot', (-.034, -W/2-.0215, 0), (.036, -W/2+.0036, .0200), shine, .005, 3)]
    egg = K.revolve('dish', [(0, -.042)]+[(.042*sin(t), -.042*cos(t)) for t in np.linspace(.12, pi-.12, 22)]+[(0, .042)], pink, 32)
    for v in egg.data.vertices:
        v.co.x, v.co.y = v.co.x*.80, v.co.y*.42
    parts.append(K.move(egg, (.0745, -.0020, .0590)))
    parts.append(_fork_along('fork_a', K.smooth([(-.062, .014, .0060), (-.112, .010, .108), (-.128, .010, .1195), (-.166, .010, .133)], 6), (0, 1, 0), white))
    parts.append(_fork_along('fork_b', K.smooth([(-.033, .006, .020), (.020, -.008, .105), (.032, -.012, .1165), (.072, -.018, .136)], 6), (0, 1, 0), white))
    return parts


def _board(name, x, thick, ys, zs, mat):
    """Upright board across x with mesh points at every ys and zs."""
    import bmesh
    bm = bmesh.new()
    grid = {}
    ny, nz = len(ys), len(zs)
    for k, a in enumerate((x-thick/2, x+thick/2)):
        for i, y in enumerate(ys):
            for j, z in enumerate(zs):
                grid[k, i, j] = bm.verts.new((a, float(y), float(z)))
    for i in range(ny-1):
        for j in range(nz-1):
            bm.faces.new([grid[0, i, j], grid[0, i, j+1], grid[0, i+1, j+1], grid[0, i+1, j]])
            bm.faces.new([grid[1, i, j], grid[1, i+1, j], grid[1, i+1, j+1], grid[1, i, j+1]])
    edge = [(i, 0) for i in range(ny)]+[(ny-1, j) for j in range(1, nz)]+[(i, nz-1) for i in range(ny-2, -1, -1)]+[(0, j) for j in range(nz-2, 0, -1)]
    for a, b in zip(edge, edge[1:]+edge[:1]):
        bm.faces.new([grid[(0, *a)], grid[(0, *b)], grid[(1, *b)], grid[(1, *a)]])
    return K._object(name, bm, mat)


@K.model
def marble_sink(ground=-.845, h=1.60):
    """The sink part of the office kitchen with the dark stone counter: a steel sink with a gooseneck tap, two white doors under it, of which the left one turns (`door`, 0 shut, opens to -x about its left edge), drawers and
    doors beside them, wall cabinets, paper towels, a soap dispenser. x points to the wall; origin: the counter's upper front edge, at the gap between the two doors."""
    white, wall = K.material('candy_white', (.86, .86, .85), .45), K.material('candy_wall_warm', (.60, .60, .54), .9)
    steel, black = K.material('candy_steel', (.55, .55, .54), .3, .9), K.material('candy_black', (.03, .03, .032), .5)
    stone = K.material('candy_marble', rough=.30, image=_marble(K.TEX/'candy_marble.jpg'))
    chrome, dark = K.material('candy_chrome', (.72, .72, .72), .15, .95), K.material('candy_dark', (.06, .06, .06), .6)
    back, left, right, f, th, low, zt = .612, 2.10, -1.50, .0203, .0190, -.7450, -.0545
    top = K.box('counter', (0, right+.0003, -.037), (back-.0003, left-.0003, 0), stone, .002, 2)
    x0, x1, y0, y1 = .093, .452, -.230, .250
    K.cut(top, K.extrude('hole', K.rounded_rect((x0, y0), (x1, y1), .040, 8), -.1, .1, stone))
    splash = K.box('splash', (back-.0303, right+.0003, .0003), (back-.0003, left-.0003, .101), stone, .0015, 1)
    for p in (top, splash):
        K.box_uv(p, .9)
    ring = lambda d, z, r=.042: [(x, y, z) for x, y in K.rounded_rect((x0+d, y0+d), (x1-d, y1-d), max(.012, r), 8)]
    parts = [top, splash, K.loft('sink', [ring(.030, -.1816, .030), ring(-.0038, -.165), ring(-.0058, -.0385),
            ring(-.020, -.0385), ring(-.020, -.0375), ring(-.0035, -.0375), ring(-.002, -.165, .040),
            ring(.032, -.180, .030)], steel)]
    parts.append(K.move(K.revolve('drain', [(0, 0), (.045, 0), (.047, .002), (.034, .0025), (.030, .0008), (0, .0008)], chrome, 32), (.300, .010, -.1797)))
    neck = K.smooth([(0, 0, .0302), (0, 0, .150), (0, 0, .230), (-.03, .014, .290), (-.085, .040, .305), (-.135, .062, .285), (-.150, .070, .235)], 6)
    tap = K.join(K.revolve('tap', [(0, 0), (.026, 0), (.026, .030), (.012, .036), (0, .036)], chrome, 24),
                 K.sweep('spout', neck, K.circle(.0090, 12), chrome, (0, 1, 0)))
    parts.append(K.move(tap, (.522, 0, .0004)))
    for i, y in enumerate((.102, -.102)):
        o = K.join(K.revolve(f'tap_{i}', [(0, 0), (.024, 0), (.024, .025), (.014, .032), (.014, .058), (0, .060)], chrome,
                             24), K.sweep('l',
                             [(0, 0, .050), (.0, (1 if i == 0 else -1)*.030, .058), (-.005, (1 if i == 0 else -1)*.080, .075)],
                             K.circle(.0065, 10), chrome, (1, 0, 0)))
        parts.append(K.move(o, (.522, y, .0004)))
    side = K.smooth([(0, 0, .0302), (0, 0, .070), (0, 0, .105), (-.022, 0, .130), (-.045, 0, .120), (-.052, 0, .092)], 5)
    parts.append(K.move(K.join(K.revolve('small_tap', [(0, 0), (.017, 0), (.017, .030), (.010, .034), (0, .034)], chrome, 20),
                               K.sweep('s', side, K.circle(.0065, 10), chrome, (0, 1, 0))), (.520, .222, .0004)))
    # Fronts. Hollow under the sink, closed boxes beside it.
    zb = low+.012
    up = lambda name, a, b, x=f+th+.0010, x1=back-.002, z0=ground+.0003, z1=-.0375, mat=white: K.box(name, (x, a, z0), (x1, b, z1), mat)
    parts += [up('board_left', .4795, .4975), up('board_right', -.4975, -.4795),
              K.box('cupboard_floor', (f+th+.0010, -.4792, low-.018), (back-.0205, .4792, low), white),
              K.box('cupboard_back', (back-.020, -.4792, ground+.0003), (back-.0025, .4792, -.0375), white),
              K.box('rail', (.0445, -.4792, -.1200), (.0625, .4792, -.0375), white),
              K.box('toe_sink', (.075, -.4792, ground+.0003), (.090, .4792, low-.0183), black)]
    for i, (a, b) in enumerate(((.4980, left-.0005), (right+.0005, -.4980))):
        parts += [up(f'carcase_{i}', a, b, z0=low), up(f'toe_{i}', a, b, .075, .090, z1=low-.0003, mat=black)]
    bar = lambda name, y, za, zb_: _pull(name, ((f-.0002, y, za), (f-.0002, y, zb_)), (-.0303, 0, 0), steel, .0045)
    flat = lambda name, y, z: _pull(name, ((f-.0002, y-.052, z), (f-.0002, y+.052, z)), (-.0303, 0, 0), steel, .0045)
    parts += [_panel_door('door_right', f, -.4770, -.0015, low, zt, th, white), bar('bar_right', -.035, -.196, -.088)]
    for j, (a, b, s) in enumerate(((.4800, .8580, 1), (.8610, 1.239, -1), (1.242, 1.62, 1), (-.858, -.4800, 1), (-1.236, -.861, -1))):
        parts += [_panel_door(f'drawer_{j}', f, a, b, -.2110, zt+.008, th, white),
                  _panel_door(f'low_door_{j}', f, a, b, low, -.2140, th, white), flat(f'drawer_bar_{j}', (a+b)/2, -.127),
                  bar(f'low_bar_{j}', b-.035 if s > 0 else a+.035, -.355, -.247),
                  K.move(K.revolve(f'lock_{j}', [(0, 0), (.0095, 0), (.0095, .003), (0, .003)], steel, 20), (f-.0002, a+.080, -.101), (0, -90, 0))]
    # Under the sink: its waste pipe and a dark tub.
    parts += [K.sweep('waste',
                      K.smooth([(.300, .010, -.1830), (.300, .010, -.36), (.33, .01, -.43), (.39, .01, -.41), (.48, .01, -.40), (.585, .01, -.40)], 5),
                      K.circle(.022, 14), K.material('candy_pipe', (.80, .80, .78), .4), (0, 1, 0)), K.box('tub',
                      (.16, .12, low+.0003), (.46, .40, low+.26), dark, .01, 2)]
    # Wall cabinets, 33 cm deep: a long one on the left, a short one over the sink, a long one on the right.
    xf = .2790
    for i, (a, b, z, cuts) in enumerate(((.4770, 2.05, .4550, 4), (-.3950, .4755, .9180, 2), (-1.45, -.3965, .4550, 3))):
        parts.append(K.box(f'upper_{i}', (xf+.0195, a, z), (back-.0003, b, 1.45), white, .001, 1))
        for k in range(cuts):
            u, v = a+(b-a)*k/cuts, a+(b-a)*(k+1)/cuts
            y = v-.036 if k % 2 == 0 else u+.036
            parts += [_panel_door(f'upper_{i}_door_{k}', xf, u+.0015, v-.0015, z+.0003, 1.45, .0192, white),
                      _pull(f'upper_{i}_bar_{k}', ((xf-.0002, y, z+.05), (xf-.0002, y, z+.155)), (-.0303, 0, 0), steel, .0045)]
    # On the wall and on the counter.
    parts += [K.box('towels', (.372, .010, .320), (back-.0003, .385, .735), steel, .014, 3),
              K.box('towels_foot', (.366, .006, .300), (back-.0003, .389, .3197), black, .008, 2),
              K.box('towel', (.470, .094, .190), (.4715, .300, .2997), K.material('candy_sheet', (.88, .88, .86), .8)),
              K.box('soap', (.500, -.375, .265), (back-.0003, -.265, .570), black, .020, 3),
              K.box('sponge', (.468, -.290, .0004), (.530, -.180, .028), K.material('candy_sponge', (.02, .10, .62), .9), .004, 2)]
    parts += [K.move(K.revolve('bottle', [(0, 0), (.036, 0), (.036, .085), (0, .085)], black, 24), (.400, -.500,
                               .0004)), K.move(K.revolve('bottle_top',
                               [(0, 0), (.033, 0), (.030, .070), (.012, .100), (.012, .125), (0, .125)],
                               K.material('candy_clear', (.45, .48, .48), .15), 24), (.400, -.500, .0856))]
    bin_ = K.box('dish_rack', (.150, .420, .0004), (.560, .725, .150), black, .012, 2)
    K.cut(bin_, K.box('hollow', (.162, .432, .015), (.548, .713, .3), black))
    plate = K.material('candy_plate', (.80, .80, .78), .3)
    parts += [bin_]+[K.move(K.revolve(f'plate_{i}', [(0, 0), (.055, 0), (.095, .012), (.095, .015), (.053, .004), (0, .004)], plate, 36),
                            (.24+.045*i, .570, .114), (0, 78, 0)) for i in range(4)]
    parts.append(K.move(K.revolve('jug', [(0, 0), (.055, 0), (.055, .130), (.040, .160), (.040, .175), (0, .175)], steel, 32), (.490, .610, .0156)))
    parts += [K.box('coffee_machine', (.180, .860, .0004), (.560, 1.110, .390), steel, .012, 3),
              K.box('microwave', (.140, 1.240, .0004), (.560, 1.740, .300), black, .008, 2)]
    # The room.
    X, Y = -2.6, 2.10
    wood = K.box('floor', (-1.35, right-1.2, ground-.08), (back+.1, left+.1, ground),
                 K.material('candy_floor', rough=.45, image=_planks(K.TEX/'candy_floor.jpg')))
    K.box_uv(wood, 1.1)
    parts += [wood,
              K.box('carpet', (X-.1, right-1.2, ground-.08), (-1.3503, left+.1, ground), K.material('candy_carpet', (.17, .18, .19), .95)),
              K.box('wall_back', (back, right-1.2, ground), (back+.1, left+.1, h), wall),
              K.box('wall_left', (X, left, ground), (back-.0003, left+.1, h), wall),
              K.box('wall_right', (X, right-1.2, ground), (back-.0003, right-1.1, h), wall),
              K.box('wall_far', (X-.1, right-1.2, ground), (X-.0003, left+.1, h), wall),
              K.box('ceiling', (X-.1, right-1.2, h+.0003), (back+.1, left+.1, h+.08), K.material('candy_ceiling', (.84, .84, .82), .9)),
              K.box('counter_end', (0, right-.018, ground+.0003), (back-.0003, right, 0), white),
              K.box('window', (X+.0003, -1.6, .10), (X+.012, 1.3, 1.25), K.material('candy_window', (.90, .95, 1.), .4, emit=3.)),
              K.box('red_chair', (-2.3, .45, ground+.0003), (-1.75, 1.0, ground+.45), K.material('candy_chair', (.70, .10, .05), .8), .04, 3)]
    lamp = K.material('candy_lamp', (1., .985, .95), .5, emit=14.)
    parts += [K.box(f'lamp_{i}', (*lo, h-.030), (*hi, h-.0005),
                    lamp) for i, (lo, hi) in enumerate((((-.75, -.55), (-.15, .65)), ((-1.95, -.55), (-1.35, .65)), ((-.75, 1.2), (-.15, 1.95))))]
    hinge = (.0223, .4775)
    door = K.join(_panel_door('door', f, .0015, .4770, low, zt, th, white), bar('door_bar', .044, -.196, -.088))
    K.move(door, (-hinge[0], -hinge[1], 0))
    return parts+[door], dict(door=K.hinged(door, (*hinge, 0), (0., 1.75), axis=(0., 0., -1.)))
