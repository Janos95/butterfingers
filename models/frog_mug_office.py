"""Objects placed side by side, 25 to 53 cm away. Sizes measured in the two room cameras of each recording."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K


@K.model
def frog_mug(r=.0410, height=.0960, wall=.0046, reach=.0745):
    """Yellow-green glazed mug with a printed frog on both sides, its strap handle towards +x. Stands on z = 0. Rings of points every 4 mm on both faces of the wall, for jaws at its rim."""
    lime, dark = K.material('frog_mug_lime', (.43, .50, .025), .16), K.material('frog_mug_frog_dark', (.05, .10, .06), .4)
    pale = K.material('frog_mug_frog_pale', (.66, .72, .55), .4)
    q = r-wall
    out = [(0, .0012), (r-.010, .0012), (r-.008, 0), (r-.0045, .0010), (r-.0012, .0050), (r, .0110)]+[(r, z) for z in np.linspace(.015, height-.0020, 21)]
    ins = [(q, z) for z in np.linspace(height-.0020, .013, 21)]+[(q-.004, .0075), (q-.010, .0055), (0, .0055)]
    mug = K.revolve('mug', out+[(r-.0012, height), (q+.0012, height)]+ins, lime, 72)
    for s in (-1, 1):                                       # the prints, a quarter turn from the handle
        ang = lambda c, s=s: np.degrees(np.arctan2(s*c.y, c.x))-100
        skin = lambda c: np.hypot(c.x, c.y) > r-.0012
        K.paint(mug, dark, lambda c, n: skin(c) and abs(ang(c)) < 38 and .068 < c.z < .076)
        K.paint(mug, pale, lambda c, n: skin(c) and (np.hypot((abs(ang(c))-13)*r*.0175, c.z-.052) < .0085))
        K.paint(mug, dark, lambda c, n: skin(c) and np.hypot(ang(c)*r*.0175, (c.z-.034)*1.2) < .0100)
    strap = K.sweep('strap', K.smooth([(r-.0026, 0, height-.0215), (r+.012, 0, height-.0195), (reach-.008, 0, height-.031),
            (reach-.004, 0, height-.051), (reach-.010, 0, .0265), (r+.010, 0, .0150), (r-.0026, 0, .0165)], 5),
                    K.rounded_rect((-.0065, -.0038), (.0065, .0038), .003, 3), lime, (0, 1, 0))
    mug = K.join(mug, strap)
    mug.name = 'mug'
    return [mug]


@K.model
def green_glue_stick(r=.0118, height=.1030):
    """Glue stick standing on z = 0: green foot, a white label with grey print, a green cap."""
    green, white = K.material('frog_mug_green', (.07, .36, .035), .3), K.material('frog_mug_label', (.72, .77, .74), .4)
    grey, pink = K.material('frog_mug_print', (.17, .27, .22), .4), K.material('frog_mug_logo', (.55, .16, .25), .4)
    a = r-.0009
    line = [(0, 0), (r-.0015, 0), (r-.0003, .0010), (r, .0025), (r, .0135),
            (a, .0142)]+[(a, z) for z in np.linspace(.018, .072, 13)]+[(a, .0755), (r, .0762), (r, .083), (r, .090),
            (r, height-.0030), (r-.0010, height-.0008), (r-.0025, height), (0, height)]
    ob = K.revolve('glue', line, green, 40)
    turn = lambda c: np.degrees(np.arctan2(c.y, c.x)) % 120
    K.paint(ob, white, lambda c, n: .0140 < c.z < .0757 and np.hypot(c.x, c.y) > a-.001)
    K.paint(ob, grey, lambda c, n: .0140 < c.z < .054 and 10 < turn(c) < 75)
    K.paint(ob, pink, lambda c, n: .0620 < c.z < .068 and 20 < turn(c) < 95)
    return [ob]


@K.model
def frog_white_table(x0=.262, x1=1.070, y0=-.690, y1=.535, ground=-.7224):
    """Large white office table, its top at z = 0, on two white steel frames."""
    white, leg = K.material('frog_mug_table_white', (.86, .87, .87), .35), K.material('frog_mug_table_leg', (.62, .63, .64), .4, .3)
    parts = [K.extrude('top', K.rounded_rect((x0, y0), (x1, y1), .004, 3), -.025, 0, white, .0012, 2)]
    for i, y in enumerate((y0+.05, y1-.11)):
        parts += [K.box(f'beam_{i}', (x0+.02, y, -.0652), (x1-.02, y+.06, -.0252), leg, .003, 1),
                  K.box(f'leg_{i}_0', (x0+.03, y, ground+.0002), (x0+.09, y+.06, -.0654), leg, .003, 1),
                  K.box(f'leg_{i}_1', (x1-.09, y, ground+.0002), (x1-.03, y+.06, -.0654), leg, .003, 1)]
    return parts


@K.model
def frog_black_stand(edge=.225, y0=-.40, y1=.42, top=-.0305, ground=-.785):
    """The arm's black table with a perforated plate; the arm is bolted to it at z = 0."""
    lack, plate = K.material('stand_black', (.030, .032, .036), .38), K.material('breadboard', (.016, .016, .018), .45)
    hole = K.material('hole', (.004, .004, .004), .9)
    parts = [K.extrude('table', K.rounded_rect((-.50, y0), (edge, y1), .03, 6), top-.030, top, lack, .003, 2),
             K.box('plate', (-.32, y0+.05, top+.0001), (edge-.012, y1-.05, -.0006), plate, .002, 2)]
    for i in range(5):
        for j in range(22):
            if (i+j) % 2:
                parts.append(K.move(K.revolve(f'hole_{i}_{j}', [(0, 0), (.0032, 0), (.0032, .0004), (0, .0004)], hole, 10),
                                    (edge-.085+.016*i, y0+.10+.028*j, -.0005)))
    return parts+[K.box(f'leg_{i}', (x, y, ground), (x+.05, y+.05, top-.0302), lack, .003,
                        1) for i, (x, y) in enumerate(((-.46, y0+.06), (edge-.10, y0+.06), (-.46, y1-.11), (edge-.10, y1-.11)))]


@K.model
def glass_office(ground=-.785, h=1.75, x0=-1.6, x1=3.6, y0=-2.7, y1=2.3):
    """CLVR's lab round the white table: brown wooden floor, white walls at both sides, ahead a dark glass front with an office behind it, black posts, a white screen, cartons, two office chairs, a radiator.
    Measured only roughly."""
    from models.kitchen_robot_stand import _oak_floor
    from models.room import ceiling, chair, lamps
    floor = K.material('frog_mug_floor', rough=.4, image=T_floor(K.TEX/'frog_mug_floor.jpg'))
    white, black = K.material('frog_mug_wall', (.66, .66, .65), .85), K.material('frog_mug_post', (.025, .025, .028), .5)
    glass = K.material('frog_mug_dark_glass', (.035, .032, .030), .12)
    brown, screen = K.material('frog_mug_carton', (.33, .20, .10), .8), K.material('frog_mug_screen', (.9, .92, .95), .4, emit=1.2)
    metal, red = K.material('frog_mug_radiator', (.75, .76, .77), .5), K.material('frog_mug_red', (.30, .02, .03), .7)
    X = 2.05                                                # the glass front
    parts = [K.slab('floor', (x0-.2, y0-.2, ground-.1), (x1, y1+.2, ground), floor, 1.2, 0),
             K.box('wall_behind', (x0-.2, y0-.2, ground), (x0, y1+.2, h), white),
             K.box('wall_right', (x0, y0-.2, ground), (x1, y0, h), white),
             K.box('wall_left', (x0, y1, ground), (x1, y1+.2, h), white), K.box('front', (X, y0+.0002, ground), (X+.04, y1-.0002, h), glass)]
    parts += [K.box(f'post_{i}', (X-.05, y, ground+.0002), (X-.0002, y+.06, h-.0002), black, .002, 1) for i, y in enumerate((-1.75, -.62, .50, 1.62))]
    parts += [K.box('column', (1.55, -.62, ground+.0002), (1.78, -.34, h-.0002), black, .004, 1),
              K.box('screen', (X-.08, -1.55, .60), (X-.052, -.80, .95), screen, .003, 1),
              K.box('screen_2', (X-.08, .62, .55), (X-.052, 1.45, .78), screen, .003, 1)]
    for i, (a, b, w, d, t, z) in enumerate(((1.25, -2.0, .55, .50, .40, 0), (1.30, -1.95, .45, .42, .34, .4004),
            (.10, 1.30, .50, .42, .52, 0), (1.35, 1.35, .42, .40, .36, 0))):
        parts.append(K.box(f'carton_{i}', (a, b, ground+.0002+z), (a+w, b+d, ground+z+t), brown, .003, 1))
    parts += [K.box('radiator', (.55, y1-.13, ground+.10), (1.35, y1-.03, ground+.72), metal, .02, 2),
              K.box('red_rack', (X-.35, -.20, .55), (X-.06, .35, 1.05), red, .02, 2)]
    for i, (x, y, yaw) in enumerate(((.82, 1.15, 160), (1.00, -1.32, 20))):
        parts += [K.move(p, (x, y, ground+.0004), (0, 0, yaw)) for p in chair()]
    return K.cut_up(parts)+[ceiling(x0, x1, y0, y1, h)]+lamps(((-.6, -.9), (-.6, 1.0), (1.0, -.9), (1.0, 1.0)), h)


def T_floor(path):
    from models.kitchen_robot_stand import _strips
    return _strips(path, [.36, .24, .15], [.24, .15, .09], 16, 2, 21)


@K.model
def small_white_cup(height=.0690):
    """Small white plastic cup upside down on its flange (z = 0), closed on top: a wide part, a step, a narrower part. Points every 3 mm on the narrow part, for the jaws."""
    k = height/.0690
    out = [(.0230, 0), (.0236, .0008), (.0232, .0022), (.0215, .0036), (.0202, .0440), (.0201, .0462), (.0196, .0474),
           (.0180, .0484)]+[(float(np.interp(z, (.050, .066), (.0178, .0166))), z) for z in np.arange(.050, .0665, .003)]+[(.0158, .0683),
           (.0140, .0690), (0, .0690)]
    inside = [(0, .0670), (.0135, .0670), (.0148, .0655), (.0160, .0490), (.0180, .0462), (.0184, .0440), (.0196, .0030), (.0200, 0)]
    return [K.revolve('cup', [(r, z*k) for r, z in inside+out], K.material('frog_mug_white_plastic', (.90, .91, .92), .35), 64)]


@K.model
def black_tape_dispenser():
    """Black desk dispenser for clear tape, 163 mm long, seen from above like a drop: wide and round at -x, narrow at the teeth at +x. Origin on the table under the hub of the white roll."""
    black = K.material('office_oven_dispenser', (.030, .030, .032), .35)
    white, steel = K.material('office_oven_tape_white', (.86, .87, .86), .35), K.material('office_oven_steel', (.62, .62, .61), .24, .9)
    tape = K.material('frog_mug_tape', (.55, .57, .62), .2)
    X = sorted({-.066, -.0645, -.061, -.055, -.047, -.038, -.034, -.028, *np.linspace(-.020, .044, 17).round(4), .050, .058, .066, .074, .084, .092, .097})
    f = lambda x, *q: float(np.interp(x, *zip(*q)))
    loops = []
    for x in X:
        w = f(x, (-.066, .0100), (-.0645, .0150), (-.061, .0215), (-.055, .0270), (-.047, .0308), (-.038, .0325),
              (-.028, .0325), (-.016, .0310), (-.004, .0293), (.006, .0277), (.016, .0260), (.030, .0235), (.050, .0200),
              (.066, .0178), (.097, .0168))
        hi = f(x, (-.066, .0440), (-.055, .0465), (-.035, .0450), (0, .0385), (.030, .0370), (.055, .0430), (.074, .0540), (.090, .0630), (.097, .0640))
        lo = f(x, (-.066, .0385), (-.055, .0240), (-.038, .0040), (-.034, 0), (.066, 0), (.074, .0040), (.084, .0200), (.097, .0560))
        r = min(.004, (hi-lo)*.3, w*.4)
        loops.append([(x, y, z) for y, z in K.rounded_rect((-w, lo), (w, hi), r, 3)])
    body = K.loft('body', loops, black)
    K.cut(body, K.box('slot', (-.040, -.0118, .0200), (.028, .0118, .070), black))
    roll = K.move(K.revolve('roll', [(.0125, -.0092), (.0222, -.0092), (.0222, .0092), (.0125, .0092)], white, 48), (0, 0, .0490), (90, 0, 0))
    hub = K.move(K.revolve('hub', [(0, -.0114), (.0118, -.0114), (.0118, .0114), (0, .0114)], black, 32), (0, 0, .0490), (90, 0, 0))
    strip = K.extrude('strip', [(.0232, .0510), (.0880, .0655), (.0880, .0660), (.0232, .0516)], -.0092, .0092, tape, axes='xzy')
    return [body, roll, hub, strip, K.box('teeth', (.0890, -.0110, .0632), (.0960, .0110, .0665), steel)]


@K.model
def gift_things():
    """What lies still on the grey cloth (ILIAD, the evening of 24 December), one fixed piece in the arm's frame, z = 0 on the cloth: umbrella, label sheets, notebook, tin, two clear trays with ribbon, clear tray with orange cloth, bows, reels."""
    from models.office_oven import gift_bow, flat_reel, flat_round_tin
    clear, violet = K.material('frog_mug_tray', (.88, .90, .92), .15, clear=.86), K.material('frog_mug_violet', (.10, .03, .20), .7)
    paper, black = K.material('frog_mug_sheet', (.86, .86, .87), .5), K.material('frog_mug_book', (.05, .05, .055), .2)
    blue = K.material('frog_mug_pen', (.03, .10, .55), .4)
    orange, wood = K.material('frog_mug_orange', (.85, .22, .03), .8), K.material('frog_mug_block', (.78, .61, .38), .6)
    parts = []

    def tray(at, yaw, a, b, h, split=False):
        t, z = .0025, .0006
        p = [K.box('tray', (-a/2, -b/2, z), (a/2, b/2, z+t), clear)]+[K.box(f'wall_{i}', lo, hi, clear) for i, (lo, hi) in enumerate((
            ((-a/2, -b/2, z+t+.0002), (-a/2+t, b/2, h)), ((a/2-t, -b/2, z+t+.0002), (a/2, b/2, h)),
            ((-a/2+t+.0002, -b/2, z+t+.0002), (a/2-t-.0002, -b/2+t, h)),
            ((-a/2+t+.0002, b/2-t, z+t+.0002), (a/2-t-.0002, b/2, h))))]
        if split:
            p.append(K.box('split', (-t/2, -b/2+t+.0002, z+t+.0002), (t/2, b/2-t-.0002, h), clear))
        parts.extend(K.move(o, (*at, 0), (0, 0, yaw)) for o in p)

    def put(obs, x, y, z=.0002, yaw=0.):
        parts.extend(K.move(o, (x, y, z), (0, 0, yaw)) for o in obs)

    tray((.690, .085), 3, .310, .150, .042, True)
    tray((.425, .080), -14, .105, .150, .050)
    tray((.790, -.500), 40, .240, .235, .045)
    put(flat_reel(band=(.86, .86, .85)), .630, .085, .0036)
    put(flat_reel(r=.027, height=.016, band=(.86, .86, .85)), .770, .080, .0036)
    parts.append(K.move(K.box('pen', (-.012, -.050, .0036), (.012, .050, .022), blue, .004, 2), (.770, -.440, 0), (0, 0, 60)))
    parts.append(K.move(K.revolve('reel_rim', [(.012, .0036), (.036, .0036), (.036, .024), (.012, .024)],
                                  K.material('frog_mug_red_reel', (.55, .05, .03), .4), 40), (.700, -.470, 0)))
    n = 28
    heap = [[(.865+f*.075*(1+.16*np.sin(3*q+1+4*z))*np.cos(q), -.545+f*.060*(1+.14*np.sin(4*q+9*z))*np.sin(q),
              z) for q in 2*np.pi*np.arange(n)/n] for f, z in ((.8, .0040), (1., .020), (.9, .050), (.6, .078), (.25,
              .092))]
    parts.append(K.loft('orange_cloth', heap, orange))
    for x, y, yaw, rgb in ((.660, -.470, 10, (.03, .30, .08)), (.695, -.545, 40, (.62, .04, .03)),
                           (.842, -.300, 25, (.70, .52, .10)), (.941, -.330, 50, (.70, .52, .10)),
                           (.987, -.145, 5, (.62, .04, .03))):
        put(gift_bow(rgb=rgb), x, y, yaw=yaw)
    put(flat_reel(r=.0400, height=.020), .474, -.462)
    put(flat_reel(r=.0400, height=.020), .390, -.392)
    put([K.box('stamp', (-.026, -.020, 0), (.026, .020, .022), wood, .002, 2)], .395, -.395, .0204, 30)
    put(flat_reel(r=.0230, height=.019, hole=.0125, side=(.86, .87, .86), band=(.80, .82, .81)), .365, -.168)
    put(flat_round_tin(r=.0390), .362, .205)
    put([K.box('book', (-.095, -.065, 0), (.095, .065, .014), paper, .002, 2), K.box('book_top', (-.094, -.064, .0142), (.094, .064, .0150), black)],
        .580, .285, yaw=112)
    put([K.box('sheets', (-.105, -.140, 0), (.105, .140, .003), paper)], .500, .500, yaw=-40)
    q = np.radians(12.)
    parts.append(K.move(K.revolve('umbrella', [(0, 0), (.012, 0), (.013, .080), (.018, .085), (.030, .20), (.040, .36), (.030, .41), (0, .42)], violet, 24),
                        (.655, .205, .0420), (0, 90, np.degrees(np.arctan2(.115, .39)))))
    return parts


@K.model
def tv_remote(length=.156, wide=.0540, thick=.0230):
    """Black television remote lying on z = 0, its white name tag at the +x end, rows of small keys. A little wider at the tag; `wide` is where the jaws take it, 5 cm from the middle. Points every 5 mm along both sides."""
    black, face = K.material('frog_mug_remote', (.028, .030, .028), .45), K.material('frog_mug_remote_face', (.040, .042, .038), .35)
    key, tag = K.material('frog_mug_remote_key', (.30, .31, .30), .5), K.material('frog_mug_remote_tag', (.80, .82, .84), .35)
    a, L = wide/2, length/2
    X = [-L, -L+.0015, -L+.005, *np.linspace(-L+.011, L-.011, 28), L-.005, L-.0015, L]
    loops = []
    for x in X:
        e = abs(x)-L                                                     # 0 at the very end
        d = .0045 if e > -.0007 else .0014 if e > -.0030 else 0
        w, lo, hi = a+float(np.interp(x, (-L, .050, L), (-.0015, 0, .0015)))-d, d*.8, thick-d*.8
        right = [(w-.0060, lo), (w-.0025, lo+.0022), (w-.0010, lo+.0065), (w-.0003, lo+(hi-lo)*.45), (w, lo+(hi-lo)*.62),
                 (w, lo+(hi-lo)*.78), (w-.0008, hi-.0014), (w-.0026, hi)]
        loops.append([(x, y, z) for y, z in right+[(-y, z) for y, z in right[::-1]]])
    parts = [K.loft('remote', loops, black), K.box('face', (-L+.008, -a+.007, thick+.0001), (L-.026, a-.007, thick+.0004), face)]
    for i in range(9):
        for j in range(3):
            if i != 4:
                parts.append(K.box(f'key_{i}_{j}', (-L+.016+.0125*i, -.0135+.0105*j, thick+.0005), (-L+.0215+.0125*i, -.0075+.0105*j, thick+.0010), key))
    parts.append(K.move(K.revolve('ring', [(.0045, 0), (.0085, 0), (.0085, .0005), (.0045, .0005)], key, 28), (-L+.0688, 0, thick+.0005)))
    parts.append(K.extrude('tag', [(L-.024, -a+.0045), (L-.013, -a+.0045), (L-.004, -a+.024), (L-.012, -a+.024)], thick+.0001, thick+.0005, tag))
    return parts


@K.model
def four_frame(length=.258, top=.2400, low=.045, thick=.0150, foot=.092):
    """Blue frame of the game four in a row: seven columns of six round holes, on two splayed feet. It stands on z = 0, long side along x."""
    blue = K.material('frog_mug_game_blue', (.035, .045, .30), .38)
    board = K.box('board', (-length/2+.010, -thick/2, low), (length/2-.010, thick/2, top), blue, .0015, 1)
    holes = [K.move(K.revolve(f'h_{i}_{j}', [(0, -.02), (.0128, -.02), (.0128, .02), (0, .02)], blue, 20),
                    (-.0966+.0322*i, 0, low+.0215+.0308*j), (90, 0, 0)) for i in range(7) for j in range(6)]
    for h in holes:
        K.cut(board, h)
    parts = [board]
    for s in (-1, 1):
        x = s*(length/2-.0050)
        parts.append(K.box(f'post_{s}', (x-.0048, -.0100, .0300), (x+.0048, .0100, top+.002), blue, .0015, 1))
        parts.append(K.extrude(f'foot_{s}',
                               [(-foot/2, 0), (foot/2, 0), (foot/2, .012), (.012, .034), (-.012, .034), (-foot/2, .012)],
                               x-.0115, x+.0115, blue, .0015, 1, axes='yzx'))
    return parts


@K.model
def dark_paperback(size=(.1755, .1060, .0280)):
    """Thick paperback lying on z = 0, dark blue cover with a yellow picture strip at the +x end; the spine towards -y, yellowish pages at the other sides. One body."""
    x, y, z = np.array(size)/2
    blue, gold = K.material('frog_mug_cover', (.055, .045, .17), .3), K.material('frog_mug_cover_picture', (.62, .33, .06), .4)
    page, print_ = K.material('frog_mug_pages', (.68, .57, .36), .9), K.material('frog_mug_cover_print', (.62, .60, .55), .4)
    z = size[2]
    parts = [K.box('pages', (-x+.0008, -y+.0010, .0008), (x-.0008, y-.0010, z-.0008), page, .0005, 1),
             K.box('front', (-x, -y, z-.0006), (x, y, z), blue), K.box('back', (-x, -y, 0), (x, y, .0006), blue),
             K.box('spine', (-x, -y, .0007), (x, -y+.0008, z-.0007), blue)]
    parts.append(K.box('picture', (x-.030, -y+.002, z+.0001), (x-.001, y-.002, z+.0003), gold))
    for i, (a, w, h) in enumerate(((-.055, .062, .013), (-.036, .080, .013), (-.010, .066, .008))):
        parts.append(K.box(f'word_{i}', (a, -w/2, z+.0001), (a+h, w/2, z+.0003), print_))
    return parts


@K.model
def frog_white_mug(r=.0410, height=.0900, wall=.0040, reach=.0720):
    """Plain white mug, its handle towards +x."""
    white, q = K.material('frog_mug_mug_white', (.80, .80, .78), .16), r-wall
    out = [(0, .0012), (r-.010, .0012), (r-.008, 0), (r-.0045, .0010), (r-.0012, .0050), (r, .0110)]+[(r, z) for z in np.linspace(.015, height-.0020, 20)]
    ins = [(q, z) for z in np.linspace(height-.0020, .013, 20)]+[(q-.004, .0075), (q-.010, .0055), (0, .0055)]
    mug = K.revolve('mug', out+[(r-.0012, height), (q+.0012, height)]+ins, white, 72)
    strap = K.sweep('strap', K.smooth([(r-.0022, 0, height-.0170), (r+.012, 0, height-.0150), (reach-.008, 0, height-.026),
            (reach-.004, 0, height-.045), (reach-.010, 0, .0245), (r+.010, 0, .0160),
            (r-.0022, 0, .0170)], 5), K.rounded_rect((-.0060, -.0036), (.0060, .0036), .003, 3), white, (0, 1, 0))
    mug = K.join(mug, strap)
    mug.name = 'mug'
    return [mug]


@K.model
def house_desk(ground=-.735):
    """The white desk at the wall of the wood-floored room (TRI) and what lies still on it. Origin at the desk's front corner on its top; x along the front edge, the wall at -y: white router, spoon, game pieces, letter tiles."""
    from models.tape_table import teaspoon
    from models.kitchen_robot_stand import _oak_floor
    white, wall = K.material('frog_mug_desk', (.80, .80, .81), .4), K.material('frog_mug_house_wall', (.74, .71, .64), .9)
    wood = K.material('frog_mug_house_floor', rough=.45, image=_oak_floor(K.TEX/'oak_floor.jpg'))
    dark, mat = K.material('frog_mug_dark_wood', (.09, .035, .022), .35), K.material('frog_mug_mat', (.10, .10, .11), .95)
    plastic, red = K.material('frog_mug_router', (.86, .87, .90), .4), K.material('frog_mug_red', (.72, .07, .02), .35)
    yellow, black = K.material('frog_mug_yellow', (.70, .75, .03), .35), K.material('frog_mug_black', (.03, .03, .03), .4)
    tile = K.material('frog_mug_tile', (.72, .66, .50), .5)
    L, W = 1.19, .400
    parts = [K.box('top', (0, -W, -.022), (L, 0, 0), white, .002, 2), K.box('body', (.030, -W+.02, -.30), (L-.030, -.018, -.0222), white, .001, 1)]
    parts += [K.box(f'drawer_{i}', (.040+.56*i, -.0178, -.285), (.585+.56*i, -.008, -.035), white, .002, 1) for i in range(2)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.04, y+.04, -.3002), white, .002,
                    1) for i, (x, y) in enumerate(((.03, -W+.02), (L-.07, -W+.02), (.03, -.058), (L-.07, -.058)))]
    parts += [K.slab('floor', (-2.6, -W-.40, ground-.05), (2.4, 2.4, ground), wood, 1.1, 0),
              K.box('wall', (-.36, -W-.12, ground+.0002), (2.4, -W-.022, 1.65), wall),
              K.box('door_post', (-.42, -W-.13, ground+.0002), (-.3602, -W-.01, 1.65), white, .003, 1),
              K.box('wall_far', (-2.6, -W-.40, ground+.0002), (-2.5, 2.4, 1.65), wall),
              K.box('wall_end', (2.3, -W-.0218, ground+.0002), (2.4, 2.4, 1.65), wall),
              K.box('wall_front', (-2.4998, 2.3, ground+.0002), (2.2998, 2.4, 1.65), wall),
              K.box('wall_side', (-2.4998, -W-.40, ground+.0002), (-.4202, -W-.30, 1.65), wall),
              K.box('ceiling', (-2.6, -W-.40, 1.6502), (2.4, 2.4, 1.70), wall),
              K.box('dark_door', (1.75, .10, ground+.0002), (1.80, 1.05, .95), dark, .004, 1),
              K.box('cabinet', (-2.35, -.55, ground+.0002), (-1.75, .30, .45), dark, .004, 1),
              K.box('mat', (-1.15, -.30, ground+.0002), (-.30, .32, ground+.008), mat, .002, 1)]
    lamp = K.material('frog_mug_house_lamp', (1., .96, .88), .5, emit=13.)
    parts += [K.box(f'lamp_{i}', (x, y, 1.61), (x+.45, y+.45, 1.6498), lamp) for i, (x, y) in enumerate(((.25, .55), (1.25, .75), (-1.0, .55)))]
    parts += [K.box('router', (-.0535, -.0535, .0003), (.0535, .0535, .222), plastic, .012, 4),
              K.box('router_grill', (-.045, -.045, .2221), (.045, .045, .2226), K.material('frog_mug_grill', (.70, .71, .74), .6))]
    # places in the arm's frame -> the desk's
    c, s, o = cos(radians(77.3)), sin(radians(77.3)), np.array([.2805, -.329])
    here = lambda x, y: (c*(x-o[0])+s*(y-o[1]), -s*(x-o[0])+c*(y-o[1]))
    for p in parts[-2:]:
        K.move(p, (*here(.6370, -.3085), 0), (0, 0, -47-77.3))
    chip = [(0, 0), (.0150, 0), (.0160, .0008), (.0160, .0042), (.0150, .0050), (0, .0050)]
    for k, (x, y, z, m) in enumerate(((.523, -.279, .0002, red), (.494, -.292, .0002, red), (.529, -.334, .0002, red),
            (.350, -.294, .0002, yellow), (.319, -.287, .0002, yellow), (.332, -.258, .0002, yellow),
            (.556, .010, .0002, black))):
        parts.append(K.move(K.revolve(f'chip_{k}', chip, m, 28), (*here(x, y), z)))
    for k, (x, y, w) in enumerate(((.5185, -.093, 20), (.511, -.114, 60), (.620, .194, 15), (.700, .330, 40),
                                   (.672, .365, 80), (.715, .395, 10), (.690, .430, 55), (.655, .455, 30))):
        parts.append(K.move(K.box(f'tile_{k}', (-.0095, -.0095, 0), (.0095, .0095, .0042), tile, .0008, 1), (*here(x, y), .0002), (0, 0, w)))
    parts += [K.move(p, (*here(.4255, .155), .0004), (0, 0, -84.5-77.3)) for p in teaspoon(L=.190, a=.0270, b=.0185)]
    return parts


@K.model
def fox_mug(r=.0425, foot=.0350, height=.0800, wall=.0055, reach=.0780):
    """Orange fox mug, a little barrel-shaped, white below with a sleeping face; its tail, white at the tip, is the handle, towards +x; the face looks to +y. Rings of points every 4 mm on both faces of the wall, for jaws at its rim."""
    orange, white = K.material('frog_mug_fox_orange', (.84, .37, .025), .22), K.material('frog_mug_fox_white', (.82, .80, .76), .22)
    dark = K.material('frog_mug_fox_dark', (.05, .035, .03), .4)
    R = lambda z: float(np.interp(z, (.004, .012, .024, .040, .056, height), (foot, foot+.0035, r-.0005, r+.0012, r+.0006, r-.0008)))
    zs = np.linspace(.014, height-.0020, 18)
    out = [(0, .0012), (foot-.010, .0012), (foot-.008, 0), (foot-.0045, .0004), (foot-.0010, .0022), (foot, .0040), (R(.009), .0090)]+[(R(z), z) for z in zs]
    ins = [(R(z)-wall, z) for z in zs[::-1]]+[(foot-.0060, .0090), (foot-.014, .0065), (0, .0065)]
    mug = K.revolve('mug', out+[(R(height)-.0012, height), (R(height)-wall+.0012, height)]+ins, orange, 80)
    skin = lambda c: np.hypot(c.x, c.y) > R(c.z)-.0012
    side = lambda c: (np.degrees(np.arctan2(c.y, c.x))-90+180) % 360-180   # degrees from the middle of the face
    K.paint(mug, white, lambda c, n: skin(c) and c.z < .030+.012*cos(radians(min(abs(side(c))*3, 180))) and abs(side(c)) < 75)
    K.paint(mug, white, lambda c, n: skin(c) and .062 < c.z < .076 and abs(abs(side(c))-38) < 11*(1-abs(c.z-.069)/.010))
    K.paint(mug, dark, lambda c, n: skin(c) and .036 < c.z < .041 and abs(abs(side(c))-34) < 11)
    tail = K.sweep('tail', K.smooth([(R(.060)-.0030, 0, .0600), (r+.014, 0, .0610), (reach-.010, 0, .050),
            (reach-.0070, 0, .034), (reach-.013, 0, .0225), (r+.008, 0, .0175), (foot+.0030, 0, .0180)], 5),
                   K.rounded_rect((-.0095, -.0055), (.0095, .0055), .005, 4), orange, (0, 1, 0))
    K.paint(tail, white, lambda c, n: c.z < .028)
    mug = K.join(mug, tail)
    mug.name = 'mug'
    return [mug]


@K.model
def row_mug(kind='grey'):
    """The other mugs of that table, handles towards +x: grey, tall (white), black, violet (a printed band), google (white with a steel rim, blue inside), small (white, dark letters)."""
    r, height, wall, reach, rgb, inside = dict(grey=(.0447, .0780, .0045, .0700, (.20, .22, .26), None),
            tall=(.0445, .1140, .0050, .0850, (.74, .75, .77), None),
            black=(.0480, .0880, .0050, .0850, (.012, .016, .015), None),
                                              violet=(.0381, .0825, .0040, .0700, (.80, .79, .72), None),
                                              google=(.0490, .0770, .0030, .0780, (.80, .81, .82), (.02, .055, .30)),
                                              small=(.0380, .0780, .0040, .0640, (.76, .76, .73), None))[kind]
    body, q = K.material(f'frog_mug_mug_{kind}', rgb, .2), r-wall
    zs = np.linspace(.015, height-.0020, max(12, round(height/.005)))
    out = [(0, .0012), (r-.012, .0012), (r-.010, 0), (r-.0060, .0010), (r-.0018, .0050), (r, .0110)]+[(r, z) for z in zs]
    mug = K.revolve('mug', out+[(r-.0010, height), (q+.0010, height)]+[(q, z) for z in zs[::-1]]+[(q-.004, .0075), (q-.010, .0055), (0, .0055)], body, 72)
    ang, skin = lambda c: np.degrees(np.arctan2(c.y, c.x)) % 360, lambda c: np.hypot(c.x, c.y) > r-.0015
    if inside:
        K.paint(mug, K.material('frog_mug_mug_blue', inside, .2), lambda c, n: np.hypot(c.x, c.y) < q+.0004 and c.z > .004)
        K.paint(mug, K.material('frog_mug_mug_rim', (.55, .56, .58), .3, .8), lambda c, n: c.z > height-.0012)
    if kind == 'violet':
        band, light = K.material('frog_mug_violet', (.10, .09, .42), .3), K.material('frog_mug_violet_light', (.27, .27, .62), .3)
        K.paint(mug, band, lambda c, n: skin(c) and .004 < c.z < height-.016 and 45 < ang(c) < 315)
        K.paint(mug, light, lambda c, n: skin(c) and .006 < c.z < height-.028 and 48 < ang(c) < 312 and sin(ang(c)*.31)*cos(c.z*330+ang(c)*.05) > .25)
    if kind in ('google', 'small'):
        K.paint(mug, K.material('frog_mug_letters', (.10, .10, .11) if kind == 'small' else (.30, .22, .30), .4), lambda c,
                n: skin(c) and (.026 < c.z < .050 if kind == 'small' else .038 < c.z < .048) and 236 < ang(c) < 296 and (ang(c) % 15) < 10)
    strap = K.sweep('strap', K.smooth([(r-.0026, 0, height-.0170), (r+.010, 0, height-.0150), (reach-.008, 0, height-.026),
            (reach-.004, 0, .5*height), (reach-.010, 0, .0245), (r+.008, 0, .0160), (r-.0026, 0, .0170)], 5),
                    K.rounded_rect((-.0060, -.0036), (.0060, .0036), .003, 3), body, (0, 1, 0))
    mug = K.join(mug, strap)
    mug.name = 'mug'
    return [mug]


@K.model
def roll_holder(r=.0620, wire=.0036, height=.2980):
    """Chrome holder for a kitchen roll, empty: a wire ring on z = 0 and a tall narrow loop from its middle."""
    chrome = K.material('frog_mug_chrome', (.62, .62, .63), .18, .9)
    ring = K.sweep('ring', [(r*cos(2*pi*k/48), r*sin(2*pi*k/48), wire) for k in range(48)]+[(r, 0, wire)], K.circle(wire, 10), chrome, (0, 0, 1))
    loop = K.sweep('loop', K.smooth([(-.0135, 0, .0080), (-.0135, 0, height-.030), (-.0115, 0, height-.010),
            (0, 0, height-wire), (.0115, 0, height-.010), (.0135, 0, height-.030),
            (.0135, 0, .0080)], 5), K.circle(wire, 10), chrome, (0, 1, 0))
    foot = K.sweep('foot', [(-r+.004, 0, wire+.0005), (0, 0, wire+.0045), (.0150, 0, wire+.0045)], K.circle(wire, 10), chrome, (0, 1, 0))
    return [ring, loop, foot]


def T_flag(path, w=1.44, h=.90):
    """Flag of California as it hangs on that wall: red stripe below, letters, a patch of grass, the bear only as a brown shape."""
    from PIL import Image, ImageDraw, ImageFont
    k = 900
    im = Image.new('RGB', (int(w*k), int(h*k)), (222, 224, 226))
    d = ImageDraw.Draw(im)
    X, Y = im.size
    d.rectangle((0, Y-.125*k, X, Y), fill=(196, 34, 16))
    d.ellipse((.52*k, Y-.44*k, 1.06*k, Y-.31*k), fill=(38, 74, 44))
    d.ellipse((.56*k, Y-.70*k, .96*k, Y-.42*k), fill=(92, 56, 34))
    d.ellipse((.90*k, Y-.72*k, 1.04*k, Y-.56*k), fill=(92, 56, 34))
    for x in (.60, .68, .86, .94):
        d.rectangle((x*k, Y-.50*k, (x+.06)*k, Y-.38*k), fill=(80, 48, 30))
    d.regular_polygon((.20*k, Y-.72*k, .07*k), 5, fill=(196, 34, 16))
    font = ImageFont.load_default(size=int(.125*k))
    for text, x0, x1 in (('CALIFORNIA', .13, .72), ('REPUBLIC', .82, 1.33)):
        a, b, c, e = font.getbbox(text)
        word = Image.new('L', (c, e), 0)
        ImageDraw.Draw(word).text((0, 0), text, 255, font, stroke_width=3)
        word = word.crop(word.getbbox()).resize((int((x1-x0)*k), int(.088*k)))
        im.paste((44, 34, 32), (int(x0*k), int(Y-.262*k)), word)
    im.save(path)
    return path


@K.model
def mug_corner(ground=-.750):
    """Corner of the IRIS flat where the mugs were sorted, in the arm's frame with z = 0 on the maple table: table, white walls with a flag, a door, a framed blueprint, chairs, and what lies still at the back: kitchen paper, bottle, carton, cloth bag, grey bin, tea towel, white case, marker."""
    from models.kitchen_robot_stand import _oak_floor
    from models.peninsula_kitchen import _maple
    from models.lab_tableware import Heap
    top = K.material('frog_mug_maple', rough=.42, image=_maple(K.TEX/'peninsula_maple.jpg'))
    edge, wall = K.material('frog_mug_maple_edge', (.72, .52, .30), .45), K.material('frog_mug_corner_wall', (.70, .69, .64), .9)
    floor = K.material('frog_mug_corner_floor', rough=.5, image=_oak_floor(K.TEX/'oak_floor.jpg'))
    door, steel = K.material('frog_mug_door', (.66, .67, .62), .6), K.material('frog_mug_hinge', (.45, .45, .46), .4, .6)
    black, wood = K.material('frog_mug_jacket', (.012, .012, .014), .95), K.material('frog_mug_pine', (.66, .47, .27), .5)
    brown, seat = K.material('frog_mug_brown_chair', (.12, .075, .05), .6), K.material('frog_mug_seat', (.10, .11, .11), .95)
    x0, x1, y0, y1, X, Y0, Y1, h = .370, 1.235, -.500, .385, 1.262, -1.080, 1.650, 1.75
    parts = [K.slab('top', (x0+.030, y0+.030, -.030), (x1-.030, y1-.030, 0), top, .9, 0)]
    parts += [K.box(n, a, b, edge, .003, 2) for n, a, b in (('rim_0', (x0, y0, -.032), (x0+.0298, y1, 0)),
                    ('rim_1', (x1-.0298, y0, -.032), (x1, y1, 0)), ('rim_2', (x0+.030, y0, -.032), (x1-.030, y0+.0298, 0)),
                    ('rim_3', (x0+.030, y1-.0298, -.032), (x1-.030, y1, 0)))]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.055, y+.055, -.0322), edge, .004,
                    2) for i, (x, y) in enumerate(((x0+.05, y0+.05), (x1-.105, y0+.05), (x0+.05, y1-.105), (x1-.105, y1-.105)))]
    parts += [K.slab('floor', (-1.9, Y0-.1, ground-.05), (X+.1, Y1+.1, ground), floor, 1.1, 0),
              K.box('wall_flag', (X, Y0-.1, ground+.0002), (X+.1, Y1+.1, h), wall),
              K.box('wall_right', (-1.9, Y0-.1, ground+.0002), (X-.0002, Y0, h), wall),
              K.box('wall_door', (-1.9, Y1, ground+.0002), (X-.0002, Y1+.1, h), wall),
              K.box('wall_behind', (-2.0, Y0-.1, ground+.0002), (-1.9002, Y1+.1, h), wall),
              K.box('ceiling', (-2.0, Y0-.1, h+.0002), (X+.1, Y1+.1, h+.05), wall)]
    flag = K.box('flag', (X-.0040, -.710, .640), (X-.0012, .735, 1.540),
                 K.material('frog_mug_flag', rough=.85, image=T_flag(K.TEX/'frog_mug_flag.jpg', 1.445, .90)))
    parts += [K.fit_uv(flag, (.735, .640), (-.710, 1.540), (1, 2)) or flag]
    parts += [K.box('door', (.170, Y1-.020, ground+.012), (1.030, Y1-.0002, 1.30), door, .002, 1),
              K.box('door_jamb', (1.034, Y1-.032, ground+.0002), (1.090, Y1-.0002, 1.35), door, .003, 1),
              K.box('closer', (.78, Y1-.075, 1.16), (1.00, Y1-.0204, 1.23), steel, .004, 2)]
    parts += [K.box(f'hinge_{i}', (1.0302, Y1-.030, z), (1.0338, Y1-.0204, z+.10), steel) for i, z in enumerate((-.40, .20, .95))]
    blue, white = K.material('frog_mug_blueprint', (.035, .060, .28), .5), K.material('frog_mug_mount', (.80, .80, .80), .7)
    frame = K.material('frog_mug_frame', (.02, .018, .018), .4)
    parts += [K.box('frame', (.420, Y0+.0002, .570), (1.035, Y0+.018, 1.400), frame, .002, 1),
              K.box('mount', (.440, Y0+.0182, .590), (1.015, Y0+.0190, 1.380), white),
              K.box('print', (.500, Y0+.0192, .650), (.955, Y0+.0200, 1.320), blue)]
    # chairs: a pine one with a jacket at the door side, two brown ones at the window side
    parts += [K.box('pine_seat', (.640, .600, -.330), (1.060, 1.010, -.290), seat, .008, 2)]+[K.box(f'pine_post_{i}',
                    (x, .985, ground+.0002), (x+.035, 1.020, .100), wood, .005, 2) for i, x in enumerate((.6002, 1.0650))]
    parts += [K.box(f'pine_rail_{i}', (.6354, .992, z), (1.0648, 1.012, z+.055), wood, .004,
                    2) for i, z in enumerate((.040, -.150))]+[K.box(f'pine_leg_{i}', (x, .610, ground+.0002),
                    (x+.035, .645, -.3302), wood, .004, 1) for i, x in enumerate((.645, 1.020))]
    parts += [K.box('jacket', (.790, .960, -.260), (1.010, .9842, .115), black, .010, 3),
              K.box('jacket_top', (.790, .9602, .1152), (1.010, 1.045, .135), black, .008, 3)]
    for i, x in enumerate((.55, 1.00)):
        parts += [K.box(f'brown_back_{i}', (x-.20, -.985, -.300), (x+.20, -.955, .120), brown, .010, 3),
                  K.box(f'brown_seat_{i}', (x-.20, -.9548, -.340), (x+.20, -.570, -.300), brown, .008, 2)]
        parts += [K.box(f'brown_leg_{i}_{j}', (x+a, b, ground+.0002), (x+a+.03, b+.03, -.3402), brown, .003,
                        1) for j, (a, b) in enumerate(((-.19, -.985), (.16, -.985), (-.19, -.61), (.16, -.61)))]
    # at the back of the table
    paper, orange = K.material('frog_mug_paper', (.86, .86, .86), .8), K.material('frog_mug_pack_orange', (.84, .27, .03), .35)
    print_ = K.material('frog_mug_pack_print', (.45, .06, .10), .35)
    for i in range(2):
        for j in range(2):
            roll = K.revolve(f'roll_{i}{j}', [(0, .001), (.060, .001), (.0605, .004),
                    *[(.0605, z) for z in (.050, .085, .130, .200, .262, .280)], (.057, .285), (.022, .285), (.0215, .262),
                    (0, .262)], paper, 40)
            K.paint(roll, orange, lambda c, n: .130 < c.z < .262 and np.hypot(c.x, c.y) > .058)
            K.paint(roll, print_, lambda c, n: .050 < c.z < .085 and np.hypot(c.x, c.y) > .058 and (np.degrees(np.arctan2(c.y, c.x)) % 60) < 26)
            parts.append(K.move(roll, (1.010+.1215*i, -.192-.1215*j, 0)))
    green, cap = K.material('frog_mug_bottle', (.10, .22, .07), .25), K.material('frog_mug_cap', (.17, .55, .06), .4)
    card, cotton = K.material('frog_mug_carton', (.33, .20, .10), .8), K.material('frog_mug_cotton', (.66, .60, .47), .95)
    bottle = K.revolve('bottle',
                       [(0, 0), (.029, 0), (.031, .003), (.031, .135), (.026, .152), (.022, .156), (.022, .182), (.020, .185), (0, .185)],
                       green, 40)
    K.paint(bottle, cap, lambda c, n: c.z > .1555)
    parts += [K.move(bottle, (1.087, -.026, .0002)),
              K.move(K.box('carton', (-.028, -.030, 0), (.028, .030, .105), card, .002, 1), (.990, -.066, .0002), (0, 0, 28))]
    lump = lambda n, a, b, hh, m: K.loft(n,
            [[(x, y, z) for x, y in K.oval(0, 0, a*q, b*q, b*q, 2.3, 32)] for z, q in ((0, .90), (hh*.15, 1.), (hh*.45, .93), (hh*.75, .66), (hh, .22))],
            m)
    parts += [K.move(lump('bag', .085, .145, .115, cotton), (1.120, .205, .0002), (0, 0, 6))]
    dark = K.material('frog_mug_bin', (.085, .090, .115), .45)
    c, s = cos(radians(-132)), sin(radians(-132))
    walls = [K.box('bin_floor', (-.10, -.145, .0002), (.10, .145, .008), dark, .002, 1)]
    walls += [K.extrude(f'bin_{i}', o, .0082, .345, dark, .001, 1) for i, o in enumerate(([(-.115, -.160), (.115, -.160), (.111, -.156), (-.111, -.156)],
            [(.115, -.1598), (.115, .1598), (.111, .1558), (.111, -.1558)],
            [(.115, .160), (-.115, .160), (-.111, .156), (.111, .156)],
            [(-.115, .1598), (-.115, -.1598), (-.111, -.1558), (-.111, .1558)]))]
    jar = K.revolve('jar',
                    [(0, 0), (.055, 0), (.060, .006), (.060, .13), (.050, .150), (.052, .152), (.052, .176), (.048, .180), (0, .180)],
                    K.material('frog_mug_jar', (.40, .44, .42), .2), 40)
    K.paint(jar, cap, lambda q, n: q.z > .1512)
    can = K.revolve('can', [(0, 0), (.032, 0), (.033, .002), (.033, .150), (0, .150)], paper, 36)
    walls += [K.move(jar, (.03, .075, .215)), K.move(can, (-.02, -.09, .235), (0, 8, 0)),
              K.box('bin_fill', (-.105, -.150, .0084), (.105, .150, .212), dark, .002, 1)]
    parts += [K.move(p, (.700, -.415, .0002), (0, 0, 42)) for p in walls]
    parts.append(Heap([(.655, -.150), (.683, -.262), (.775, -.300), (.862, -.280), (.900, -.160), (.850, -.112),
                       (.788, -.108), (.735, -.106), (.698, -.096), (.678, -.118)], (.775,
                       -.195), .030, 8, 5).mesh('towel', K.material('frog_mug_towel', (.70, .70, .69), .95)))
    parts += [K.move(K.box('case', (-.0300, -.0230, 0), (.0300, .0230, .0215), K.material('case_white', (.90, .90, .89), .2), .0095, 6),
                     (.5225, .0870, .0002), (0, 0, 116))]
    pen, label = K.material('frog_mug_pen', (.80, .80, .78), .4), K.material('frog_mug_pen_dark', (.05, .05, .055), .4)
    marker = K.revolve('marker',
                       [(0, 0), (.0095, 0), (.0105, .001), (.0105, .040), (.0085, .043), (.0085, .050), (.0045, .054), (.0030, .071), (0, .071)],
                       pen, 28)
    K.paint(marker, label, lambda q, n: q.z < .009 or .034 < q.z < .040)
    parts.append(K.move(K.move(marker, (0, 0, 0), (0, 90, 0)), (.5190, .0372, .0108), (0, 0, -9)))
    lamp = K.material('frog_mug_corner_lamp', (1., .97, .90), .5, emit=14.)
    return parts+[K.box(f'lamp_{i}', (x, y, h-.04), (x+.45, y+.45, h-.0002), lamp) for i, (x, y) in enumerate(((.10, -.55), (.10, .60), (-.90, .10)))]


@K.model
def fire_remote(length=.1400, wide=.0470, thick=.0105):
    """Flat grey remote of a television stick lying on z = 0, its round pad at the +x end. Points every 5 mm along both sides, for the jaws."""
    shell, pad = K.material('frog_mug_remote_grey', (.060, .062, .070), .35), K.material('frog_mug_remote_pad', (.016, .016, .018), .45)
    line = K.subdivide(K.rounded_rect((-length/2, -wide/2), (length/2, wide/2), .0125, 6), .005)
    parts = [K.extrude('remote', line, 0, thick, shell, .0016, 2)]
    disk = lambda n, x, y, r, z=.0004: K.move(K.revolve(n, [(0, 0), (r, 0), (r, z), (0, z)], pad, 36), (x, y, thick+.00005))
    parts += [disk('ring', .031, 0, .0185), disk('mic', .0595, 0, .0050), disk('key_0', .0025, -.0095, .0062), disk('key_1', -.0140, -.0095, .0062)]
    parts.append(K.extrude('volume', K.rounded_rect((-.0205, .0035), (.0090, .0155), .0058, 6), thick+.00005, thick+.00045, pad))
    remote = parts[0]
    for p in parts[1:]:
        remote = K.join(remote, p)
    remote.name = 'remote'
    return [remote]


@K.model
def cube_tray(size=.1300, height=.0540, wall=.0055, floor=.0058):
    """`counter_toy_tray` with three wooden cubes in it, one of them red, one yellow, one plain; one body."""
    from models.motions import _ply, _toy
    a, w = size/2, wall
    ring = lambda d, h: [(u, v, h) for u, v in ((-a+d, -a+d), (a-d, -a+d), (a-d, a-d), (-a+d, a-d))]
    tray = K.box_uv(K.loft('tray', [ring(0, 0), ring(0, height), ring(w, height), ring(w, floor)], _ply()), .2)
    h = .0125
    for i, (x, y, yaw, m) in enumerate(((-.012, .022, 20, _toy('red')),
            (.022, .030, -12, K.material('cube_maple', (.80, .66, .46), .6)), (.006, -.032, 12, _toy('yellow')))):
        tray = K.join(tray, K.move(K.box(f'cube_{i}', (-h, -h, 0), (h, h, 2*h), m, .0012, 1), (x, y, floor-.0004), (0, 0, yaw)))
    tray.name = 'tray'
    return [tray]


@K.model
def slate_table(ground=-.740):
    """The grey meeting room (TRI) with its long white table running from the arm to the front right, in the arm's frame, z = 0 the table's top; and what lies still on it: snack bag under a black cloth, bowl with cookies, zigzag bowl with chips, book with an empty zigzag bowl, white plates, laptop, white board plate with magnets, carton, cream bottle, mug, tissue box, clear tub, capsule and green octagon."""
    from models.motions import _items, _toy, _zigzag
    from models.meeting_laptop import _heap, white_grey_room, silver_laptop, yeti
    parts = []
    for p in white_grey_room(ground=ground):
        if p.name.startswith(('table', 'pillar', 'breadboard', 'clamp', 'slate')):
            K.bpy.data.objects.remove(p)
        else:
            parts.append(K.move(p, (.048, .324, 0), (0, 0, -38)))
    white, grey = K.material('table_white', (.86, .86, .85), .28), K.material('leg_dark', (.10, .10, .11), .5)
    near = [(.760, -.982), (.540, -.796), (.360, -.615), (.225, -.420), (.168, -.270), (.147, -.130), (.157, 0),
            (.196, .100), (.240, .172), (.300, .262), (.391, .388), (.470, .465), (.555, .520), (.660, .560), (.760, .562),
            (.860, .510), (1.040, .368)]
    parts.append(K.extrude('table', [(3.40, -3.18), *[tuple(p[:2]) for p in K.smooth([(*p, 0) for p in near], 4)], (4.12, -2.02)], -.030, 0, white, .004, 2))
    parts += [K.move(K.box(f'pillar_{i}', (-.2, -.2, ground+.0002), (.2, .2, -.0302), grey, .01, 2), (x, y, 0),
                     (0, 0, -38)) for i, (x, y) in enumerate(((.95, -.30), (2.4, -1.45)))]
    mesh, steel = K.material('chair_mesh', (.27, .28, .27), .85), K.material('chair_dark', (.05, .05, .055), .5)
    for i, (x, y, yaw) in enumerate(((.42, 1.05, 8), (.50, -1.30, 215))):
        chair = [K.box(f'n{i}back', (-.22, .20, -.20), (.22, .235, .24), mesh, .012, 3),
                 K.box(f'n{i}seat', (-.23, -.22, -.30), (.23, .20, -.25), steel, .012, 3),
                 K.box(f'n{i}post', (-.03, .19, -.27), (.03, .1995, -.02), steel),
                 K.box(f'n{i}leg', (-.025, -.03, ground+.05), (.025, .02, -.3002), steel),
                 K.box(f'n{i}foot', (-.26, -.03, ground+.0003), (.26, .02, ground+.0498), steel)]
        parts += [K.move(p, (x, y, 0), (0, 0, yaw)) for p in chair]
    parts += _items([('book', .7200, -.2500, -3, (.200, .235, .044)), ('carton', 1.150, .030, 57, (.10, .20, .05)),
                     ('tissue', 1.360, -.480, 55), ('octagon', .7800, -.3890, 10)])
    parts += [K.move(p, (.830, -.735, 0), (0, 0, -130)) for p in silver_laptop(q0=100, fixed=True)]
    parts += [K.move(p, (1.165, -.235, 0)) for p in yeti()]
    zig = K.material('paper_zigzag', rough=.7, image=_zigzag(K.TEX/'zigzag.png'))
    chips, cookie = K.material('frog_mug_chips', (.80, .34, .03), .7), K.material('frog_mug_cookie', (.46, .24, .09), .8)
    bowl = K.material('frog_mug_bowl_white', (.84, .84, .83), .45)
    for n, x, y, z in (('full', .6230, -.0060, .0002), ('empty', .7350, -.2530, .0445)):
        ob = K.revolve(f'zigzag_{n}', [(0, .0003), (.046, .0003), (.070, .024), (.0695, .0252), (.0455, .002), (0, .002)], zig, 64)
        uv = ob.data.uv_layers.active.data
        for f in ob.data.polygons:
            for li in f.loop_indices:
                uv[li].uv = uv[li].uv[0]*4, uv[li].uv[1]
        parts.append(K.move(ob, (x, y, z)))
    parts.append(K.move(_heap('chips', .050, .050, .022, chips, 5), (.6230, -.0060, .0030)))
    parts.append(K.move(K.revolve('cookie_bowl',
                                  [(0, .0002), (.046, .0002), (.071, .048), (.0755, .0485), (.0755, .052), (.068, .052), (.044, .0040), (0, .0040)],
                                  bowl, 64), (.5280, .0990, 0)))
    parts += [K.move(K.revolve(f'cookie_{i}', [(0, 0), (.026, 0), (.028, .003), (.027, .008), (.020, .0105), (0, .011)], cookie, 28),
                     (.5280+x, .0990+y, z),
                     (12, 0, 40*i)) for i, (x, y, z) in enumerate(((-.018, -.014, .012), (.020, .010, .013), (-.012, .022, .026), (.014, -.018, .030)))]
    parts += [K.move(K.revolve(f'plate_{i}', [(0, .0002), (.075, .0002), (r, .013), (r, .0145), (.074, .0022), (0, .0022)], bowl, 56),
                     (x, y, 0)) for i, (r, x, y) in enumerate(((.095, .925, -.150), (.080, 1.105, -.135)))]
    black, blue = K.material('frog_mug_cloth_black', (.022, .023, .026), .95), K.material('frog_mug_bag_blue', (.02, .10, .55), .35)
    bag = K.material('frog_mug_bag', (.40, .42, .46), .35)
    parts += [K.move(K.extrude('snack_bag', K.rounded_rect((-.085, -.050), (.085, .055), .006, 3), .0002, .014, bag, .005, 2), (.3180, .1230, 0), (0, 0, 40)),
              K.move(K.extrude('bag_edge', K.rounded_rect((-.103, -.050), (-.0853, .055), .004, 2), .0002, .010, blue, .003, 2),
                     (.3180, .1230, 0), (0, 0, 40)), K.move(_heap('cloth', .108, .062, .040, black, 5),
                     (.3550, .1260, .0142), (0, 0, 35))]
    sheet, magnet = K.material('frog_mug_sheet', (.74, .75, .77), .35), K.material('frog_mug_magnet', (.20, .21, .23), .4)
    parts.append(K.extrude('sheet', [(.873, .497), (.700, .372), (.919, .152), (1.130, .305)], .0002, .0060, sheet, .001, 1))
    parts += [K.move(K.box(f'magnet_{i}', (-.022, -.006, 0), (.022, .006, .008), magnet, .001, 1), (x, y, .0062),
                     (0, 0, w)) for i, (x, y, w) in enumerate(((.82, .37, 20), (.87, .29, 60), (.93, .25, 35), (.98, .36, 80)))]
    parts += [K.box('strip', (1.02, -.360, .0002), (1.06, -.200, .026), bowl, .003, 1)]
    mug = K.revolve('mug', [(0, .0002), (.036, .0002), (.041, .006), (.043, .100), (.039, .100), (.037, .008), (0, .008)], bowl, 40)
    red = K.material('frog_mug_red', (.72, .07, .02), .35)
    K.paint(mug, red, lambda c, n: .086 < c.z < .094)
    parts += [K.move(mug, (1.190, .210, 0)), K.move(K.sweep('mug_ear',
                           K.smooth([(.041, 0, .080), (.070, 0, .078), (.074, 0, .045), (.040, 0, .022)], 5),
                           K.circle(.0055, 10), red, (0, 1, 0)), (1.190, .210, 0), (0, 0, 120))]
    parts += [K.move(p, (.4560, -.4030, .0245), (90, 0, 85)) for p in _items([('kcup', 0, 0, 0)])]
    parts.append(K.move(K.extrude('green', K.circle(.0190, 8), .0002, .030, _toy('green'), .0008, 1), (.4550, -.3760, .0188), (90, 0, 95)))
    return parts


@K.model
def frog_scoop(r=.0385, foot=.0310, height=.0330, wall=.0045, neck=.0750):
    """Blue measuring scoop with three white cubes in it, its flat handle to +x stuck into a black block of two pieces that lies across it and keeps it level; one body. Rings of points every 4 mm on both faces of the wall, for jaws at its rim."""
    blue, white = K.material('frog_mug_scoop_blue', (.045, .36, .62), .4), K.material('frog_mug_scoop_cube', (.80, .79, .74), .5)
    black = K.material('frog_mug_block_black', (.016, .016, .018), .5)
    R = lambda z: foot+(r-foot)*z/height
    zs = np.linspace(.004, height-.0012, 8)
    cup = K.revolve('scoop', [(0, 0), (foot-.0015, 0), (foot, .0015)]+[(R(z), z) for z in zs]+[(r-.0010, height),
                              (r-wall+.0010, height)]+[(R(z)-wall, z) for z in zs[::-1] if z > .006]+[(foot-wall-.002, .0045),
                              (0, .0045)], blue, 88)
    ear = K.loft('ear', [[(x, -w, height-.0052), (x, w, height-.0052), (x, w, height-.0012),
                          (x, -w, height-.0012)] for x, w in ((r-.0030, .0135), (r+.004, .0095), (r+.012, .0080),
                          (neck+.012, .0080))], blue)
    ob = K.join(cup, ear)
    ob = K.join(ob, K.box('block', (neck, -.0530, 0), (neck+.0420, .0530, .0360), black, .0030, 2))
    ob = K.join(ob, K.box('knob', (neck+.0415, -.0280, .0040), (neck+.0610, .0280, .0320), black, .0025, 2))
    for i, (x, y, z, w) in enumerate(((-.010, -.004, .0043, 5), (.006, -.012, .0043, 30), (.002, .013, .0043, 80))):
        ob = K.join(ob, K.move(K.box(f'cube_{i}', (-.0085, -.0085, 0), (.0085, .0085, .0130), white, .0010, 1), (x, y, z), (0, 0, w)))
    ob.name = 'scoop'
    return [ob]


@K.model
def flat_fork():
    """Steel fork of 199 mm lying on z = 0, the handle's end at x = 0, tines to +x; origin there."""
    from models.kitchen_island import fork
    return fork('fork', .199, .0105, .0135)


@K.model
def flat_knife():
    """Steel table knife of 250 mm lying on z = 0 along x, the round end of its handle at 0."""
    steel = K.material('frog_mug_steel', (.52, .51, .49), .28, .85)
    line = [(0, -.004), (.004, -.0085), (.015, -.0092), (.030, -.0085), (.050, -.0070), (.075, -.0055), (.100, -.0060)]
    grip = K.extrude('knife', line+[(x, -y) for x, y in line[::-1]], .0002, .0055, steel, .0012, 2)
    blade = K.extrude('blade', [(.0995, -.0062), (.125, -.0102), (.200, -.0105), (.232, -.0085), (.246, -.0040),
                                (.250, .0020), (.246, .0062), (.225, .0075), (.0995, .0060)], .0012, .0030, steel, .0004, 1)
    ob = K.join(grip, blade)
    ob.name = 'knife'
    return [ob]


@K.model
def maple_window_table(ground=-.780):
    """The maple table at the window (TRI 52ca9b6a, 2 November), in a frame of its own: x along the table towards the window, y across, z = 0 its top, the arm's foot at (0, 0). With what lies still on it: letter tiles, yellow banana bag, black remote, towel with paper, mug with a spoon, black turner, small press, stone slab at the window; the room roughly."""
    from models.kitchen_robot_stand import _oak_floor
    from models.peninsula_kitchen import _maple
    from models.meeting_laptop import _heap
    wood = K.material('frog_mug_maple', rough=.42, image=_maple(K.TEX/'peninsula_maple.jpg'))
    wall, white = K.material('frog_mug_cream', (.62, .56, .43), .9), K.material('frog_mug_white_paint', (.78, .78, .76), .6)
    floor = K.material('frog_mug_house_floor', rough=.45, image=_oak_floor(K.TEX/'oak_floor.jpg'))
    day, orange = K.material('frog_mug_daylight', (.92, .97, 1.), .5, emit=5.), K.material('frog_mug_couch', (.42, .09, .02), .9)
    black, stone = K.material('frog_mug_block_black', (.016, .016, .018), .5), K.material('frog_mug_slab', (.45, .44, .42), .8)
    U0, U1, V0, V1, h = .190, 1.150, .092, .985, 1.60
    parts = [K.slab('top', (U0, V0, -.022), (U1, V1, 0), wood, .9, .002)]
    parts += [K.box(f'leg_{i}', (x, y, ground+.0002), (x+.05, y+.05, -.0222), white, .003,
                    1) for i, (x, y) in enumerate(((U0+.04, V0+.04), (U1-.09, V0+.04), (U0+.04, V1-.09), (U1-.09, V1-.09)))]
    X, Y0, Y1, XB = 1.200, -1.05, 1.90, -2.2
    parts += [K.slab('floor', (XB-.1, Y0-.1, ground-.05), (X+.1, Y1+.1, ground), floor, 1.1, 0),
              K.box('wall_left', (XB, Y1, ground+.0002), (X, Y1+.1, h), wall),
              K.box('wall_door', (XB, Y0-.1, ground+.0002), (X, Y0, h), white),
              K.box('wall_behind', (XB-.1, Y0-.1, ground+.0002), (XB-.0002, Y1+.1, h), wall),
              K.box('wall_low', (X+.0002, Y0-.1, ground+.0002), (X+.1, Y1+.1, -.030), wall),
              K.box('wall_a', (X+.0002, Y0-.1, -.0298), (X+.1, -.090, h), wall),
              K.box('wall_b', (X+.0002, .905, -.0298), (X+.1, Y1+.1, h), wall),
              K.box('wall_top', (X+.0002, -.0898, .70), (X+.1, .9048, h), wall),
              K.box('ceiling', (XB-.1, Y0-.1, h+.0002), (X+.1, Y1+.1, h+.05), white), K.box('pane', (X+.060, -.0896, -.0296), (X+.070, .9046, .6998), day)]
    parts += [K.box(n, a, b, white, .003, 1) for n, a, b in (('sash_0', (X-.012, -.140, -.040), (X, -.088, .750)),
                    ('sash_1', (X-.012, .903, -.040), (X, .955, .750)),
                    ('sash_2', (X-.012, -.0878, .700), (X, .9028, .750)),
                    ('sash_3', (X-.012, -.0878, -.040), (X, .9028, .008)),
                    ('sash_4', (X+.030, -.0890, .330), (X+.055, .9040, .365)))]
    parts += [K.box('door', (.20, Y0+.0002, ground+.01), (1.00, Y0+.030, 1.20), white, .003, 1),
              K.box('door_panel', (.32, Y0+.0302, -.20), (.88, Y0+.036, 1.0), wall, .002, 1),
              K.box('couch', (-1.25, 1.05, ground+.0002), (-.35, 1.75, -.35), orange, .05, 3),
              K.box('couch_back', (-1.25, 1.50, -.3498), (-.35, 1.75, .02), orange, .05, 3),
              K.box('picture', (-.25, Y1-.030, -.10), (.15, Y1-.0002, .25), white, .003, 1)]
    parts += [K.box('chair_seat', (.42, 1.12, -.330), (.84, 1.50, -.295), white, .006, 2)]+[K.box(f'chair_post_{i}',
                    (x, 1.46, -.2948), (x+.035, 1.495, .150), white, .003,
                    1) for i, x in enumerate((.42, .805))]+[K.box(f'chair_rail_{i}', (.4552, 1.468, z),
                    (.8048, 1.488, z+.05), white, .003, 1) for i, z in enumerate((.095, -.10))]
    parts += [K.box(f'chair_leg_{i}', (x, y, ground+.0002), (x+.035, y+.035, -.3302), white, .003,
                    1) for i, (x, y) in enumerate(((.42, 1.13), (.805, 1.13), (.42, 1.46), (.805, 1.46)))]
    parts += [K.box('lamp_post', (.985, 1.50, ground+.0002), (1.005, 1.52, .55), black, .003, 1),
              K.move(K.revolve('lamp_shade', [(0, .10), (.06, .10), (.12, 0), (.115, 0), (.055, .094), (0, .094)], black, 40), (.93, 1.47, .45))]
    here = lambda x, y: ((x-y)/2**.5, (x+y)/2**.5)            # from the arm's frame
    tile, ink = K.material('frog_mug_letter_tile', (.80, .79, .74), .45), K.material('frog_mug_ink', (.05, .05, .05), .5)
    for i, (x, y, w) in enumerate(((.6532, .051, 40), (.6464, .0131, 20), (.6660, -.0071, 35), (.6352, -.0170, 30),
                                   (.6543, -.0320, 45), (.6795, -.0390, 25), (.6604, -.0553, 40), (.6918, -.0629, 70),
                                   (.7453, -.0750, 30), (.6919, -.1248, 60), (.7596, -.320, 20), (.6576, -.2785, 50),
                                   (.6455, -.2966, 55), (.6867, -.3509, 15))):
        t = K.join(K.box(f'tile_{i}', (-.0090, -.0090, 0), (.0090, .0090, .0044), tile, .0009, 1),
                   K.box(f'ink_{i}', (-.0045, -.0014, .0042), (.0045, .0014, .00455), ink))
        parts.append(K.move(t, (*here(x, y), .0002), (0, 0, w)))
    yellow, dark = K.material('frog_mug_bag_yellow', (.80, .68, .03), .6), K.material('frog_mug_bag_label', (.10, .06, .04), .5)
    bag = K.loft('bag', [[(x, y, z) for x, y in K.oval(0, 0, .092*q, .052*q, .052*q, 2.0, 36)] for z, q in ((0, .62),
            (.012, .90), (.034, 1.), (.052, .90), (.0555, .78), (.040, .60))], yellow)
    parts += [K.move(bag, (*here(.733, .066), .0002), (0, 0, -80)),
              K.move(K.box('remote', (-.085, -.020, 0), (.085, .020, .022), black, .003, 2), (*here(.818, .108), .0002), (0, 0, 45-104))]
    cloth, paper = K.material('frog_mug_white_towel', (.66, .66, .74), .95), K.material('frog_mug_paper_towel', (.76, .75, .74), .9)
    parts += [K.move(_heap('towel', .150, .085, .035, cloth, 7), (*here(1.190, -.030), 0), (0, 0, 85)),
              K.move(_heap('paper', .095, .088, .034, paper, 4), (*here(1.040, -.115), 0), (0, 0, 60))]
    mug = K.revolve('mug',
                    [(0, .0002), (.032, .0002), (.036, .004), (.0425, .030), (.0430, .092), (.0395, .092), (.0385, .032), (.031, .006), (0, .006)],
                    K.material('frog_mug_mug_white', (.80, .80, .78), .16), 48)
    ear = K.sweep('mug_ear', K.smooth([(.0405, 0, .076), (.066, 0, .074), (.070, 0, .050), (.0405, 0, .024)], 5),
                  K.rounded_rect((-.0055, -.0035), (.0055, .0035), .003, 3),
                  K.material('frog_mug_mug_white', (.80, .80, .78), .16), (0, 1, 0))
    steel = K.material('frog_mug_steel', (.52, .51, .49), .28, .85)
    spoon = K.sweep('spoon', K.smooth([(-.020, 0, .010), (.012, 0, .070), (.045, 0, .125), (.075, 0, .172)], 4),
                    K.rounded_rect((-.0055, -.0009), (.0055, .0009), .0008, 2), steel, (0, 1, 0))
    at = here(.7990, -.2590)
    parts += [K.move(mug, (*at, 0)), K.move(ear, (*at, 0), (0, 0, 45-158)), K.move(spoon, (*at, .0002), (0, 0, 45+28))]
    turner = K.extrude('turner',
                       [(-.052, -.030), (.052, -.040), (.056, .030), (.034, .062), (.010, .075), (-.010, .075), (-.030, .062), (-.054, .032)],
                       .0002, .0045, black, .001, 1)
    stick = K.sweep('turner_grip', K.smooth([(0, .0762, .0075), (.002, .150, .015), (.004, .280, .018)], 4), K.circle(.0070, 10), black, (0, 0, 1))
    parts += [K.move(p, (*here(.895, -.297), 0), (0, 0, 45+118)) for p in (turner, stick)]
    press = K.material('frog_mug_press_wood', (.50, .31, .16), .6)
    parts += [K.move(K.box('press', (-.060, -.030, 0), (.060, .030, .045), black, .004, 2), (*here(.985, -.385), .0002), (0, 0, 80)),
              K.move(K.revolve('press_roll', [(0, 0), (.018, 0), (.018, .12), (0, .12)], press, 28), (*here(1.055, -.285), .0190), (0, 90, 78))]
    parts += [K.move(K.box('slab', (-.018, -.120, 0), (.018, .120, .240), stone, .003, 1), (U1-.030, .800, .0002), (0, 0, 8))]
    lamp = K.material('frog_mug_corner_lamp', (1., .97, .90), .5, emit=14.)
    return parts+[K.box(f'lamp_{i}', (x, y, h-.04), (x+.4, y+.4, h-.0002), lamp) for i, (x, y) in enumerate(((.25, -.35), (-.75, .60)))]
