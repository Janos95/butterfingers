"""The grey kitchen corner at Mila (DROID recordings REAL+b04f2af4+2023-05-21): counter over an open shelf with two microwaves, a second counter with drawers, a wide frying pan, plates, a sponge and what stands about.

Sizes from triangulated edges, circles and corners in both room cameras."""
from math import pi

import numpy as np

from models import kit as K, textures as T
from models.pot_and_towels import _towel_picture


def _laminate(path):
    """Grey laminate with fine lines along u."""
    n = 1024
    f, g = T._noise(n, n, (260, 3), 21), T._noise(n, n, (6, 4), 22)
    return T._save(path, T._mix((.315, .305, .300), (.435, .425, .415), np.clip(.75*f+.25*g, 0, 1)))


@K.model
def wide_frying_pan(r=.1595, height=.0590, foot=.1210, wall=.0030):
    """Frying pan, 32 cm, dark aubergine, with a long black handle towards +x that rises from the wall and ends 35 cm from the middle, with a hole near its end.
    The handle has mesh points every 4 mm along the part the jaws hold (.22 to .33 m from the middle)."""
    out_, inn_, lip, steel, black = (K.material('fry_out', (.080, .040, .052), .30, .25),
            K.material('fry_in', (.072, .050, .060), .24, .2), K.material('fry_lip', (.045, .035, .04), .3, .2),
                                     K.material('fry_steel', (.55, .55, .54), .25, .9), K.material('fry_grip', (.018, .018, .019), .42))
    h = height
    side = [tuple(p) for p in K.smooth([(foot, .0014), (.1310, .0085), (.1430, .0240), (.1535, .0440), (r, h-.0024)], 5)]
    inner = [tuple(p) for p in K.smooth([(r-wall, h-.0018), (.1500, .0440), (.1395, .0252), (.1275, .0120), (.1165, .0058)], 5)]
    pan = K.revolve('pan',
                    [(0, 0), (.040, 0), (.080, 0), (foot-.005, 0)]+side+[(r-.0004, h-.0006), (r-wall/2, h)]+inner+[(.080, .0050), (.040, .0050), (0, .0050)],
                    out_, 120)
    K.paint(pan, inn_, lambda c, n: (c.x*n.x+c.y*n.y < 0 or n.z > .5) and c.z > .004)
    K.paint(pan, lip, lambda c, n: c.z > h-.0022)
    stub = K.sweep('stub', K.smooth([(.1510, 0, .0370), (.1620, 0, .0395), (.1780, 0, .0480)], 4),
                   K.rounded_rect((-.0110, -.0065), (.0110, .0065), .005, 4), steel, (0, 1, 0))
    line = [(.1690, .0425, .0135, .0095), (.1750, .0480, .0160, .0118), (.1900, .0590, .0165, .0125),
            (.2080, .0675, .0158, .0122), (.2300, .0715, .0146, .0112), (.2600, .0735, .0140, .0105),
            (.2900, .0755, .0145, .0100), (.3150, .0780, .0160, .0095), (.3350, .0800, .0172, .0088),
            (.3455, .0810, .0168, .0080), (.3500, .0811, .0148, .0070), (.3525, .0812, .0105, .0050)]
    P = [np.array(p) for p in K.smooth([(a, b, c) for a, b, c, _ in line], 1)]
    x = np.r_[np.linspace(.1690, .2150, 14), np.arange(.2190, .3340, .0040), np.linspace(.3360, .3525, 9)]
    q = np.array(line)
    rings = []
    for a in x:
        z, w, t = (np.interp(a, q[:, 0], q[:, i]) for i in (1, 2, 3))
        rings.append([(a, w*(1 if c > 0 else -1)*abs(c)**.75, z+t*(1 if s > 0 else -1)*abs(s)**.75) for c, s in K.circle(1., 36)])
    grip = K.loft('grip', rings, black)
    hole = K.extrude('hole', K.oval(.3330, 0, .0085, .0068, .0068, 2., 28), .05, .11, black)
    K.cut(grip, hole)
    pan = K.join(K.join(pan, stub), grip)
    pan.name = 'pan'
    return [pan]


@K.model
def frying_red_plate(r=.1330, height=.0190):
    """Big shiny red dinner plate with a wide rim."""
    red = K.material('plate_red', (.66, .055, .008), .16)
    under = [tuple(p) for p in K.smooth([(.0800, .0004), (.0890, .0045), (.1000, .0105), (.1200, .0142), (r, height-.0018)], 5)]
    top = [tuple(p) for p in K.smooth([(r-.0016, height), (.1190, .0180), (.0990, .0150), (.0890, .0092), (.0780, .0068)], 5)]
    return [K.revolve('plate', [(0, .0020), (.070, .0020), (.0725, 0), (.0785, 0)]+under+[(r, height-.0008)]+top+[(.040, .0064), (0, .0064)], red, 112)]


@K.model
def yellow_sponge(size=(.080, .058, .0235)):
    """Yellow kitchen sponge with a dark green scouring side below, its corners rounded and its top a little uneven."""
    x, y, z = size[0]/2, size[1]/2, size[2]
    yellow, green = K.material('sponge_yellow', (.66, .68, .24), .95), K.material('sponge_green', (.035, .10, .055), .95)
    body = K.extrude('sponge', K.subdivide(K.rounded_rect((-x, -y), (x, y), .009, 4), .012), 0, z, yellow, .003, 2)
    K.paint(body, green, lambda c, n: c.z < .0045)
    return [body]


def _along(name, x0, x1, y0, y1, z0, z1, mat, r=.0015):
    return K.box(name, (x0, y0, z0), (x1, y1, z1), mat, r, 1)


def _pull(name, xs, y, z, steel):
    """Straight bar handle in front (+y) of a drawer at y."""
    a, b = xs
    return K.sweep(name,
                   K.smooth([(a, y-.002, z), (a, y+.022, z), (a+.012, y+.030, z), (b-.012, y+.030, z), (b, y+.022, z), (b, y-.002, z)], 3),
                   K.circle(.0055, 10), steel, (0, 0, 1))


@K.model
def grey_kitchen(top=.098, ground=-.81, h=1.70):
    """The kitchen corner and its room in the arm's frame. The front edge of the counter is at x = .54, the wall behind it at x = 1.375."""
    grey, panel = K.material('mk_laminate', rough=.42, image=_laminate(K.TEX/'cart_laminate.jpg')), K.material('mk_panel', (.33, .325, .32), .5)
    wall, white = K.material('mk_wall', (.76, .76, .75), .85), K.material('mk_white', (.80, .80, .82), .35)
    inner = K.material('mk_shelf', (.84, .85, .88), .35)
    floor, steel = K.material('mk_floor', (.52, .51, .42), .6), K.material('mk_steel', (.55, .55, .54), .28, .85)
    black, dark = K.material('mk_black', (.014, .014, .015), .5), K.material('mk_glass', (.020, .022, .022), .10)
    X, B, S = .540, 1.375, -1.60                          # front edge, wall behind, side wall
    parts = [K.box('floor', (-1.7, S-.1, ground-.1), (B+.1, 2.70, ground), floor),
             K.box('wall_back', (B, S-.1, ground+.0002), (B+.1, 2.70, h), wall),
             K.box('wall_side', (-1.7, S-.1, ground+.0002), (B-.0002, S, h), wall),
             K.box('wall_left', (-1.7, 2.58, ground+.0002), (B-.0002, 2.70, h), wall),
             K.box('wall_near', (-1.8, S-.1, ground+.0002), (-1.7002, 2.70, h), wall),
             K.box('ceiling', (-1.8, S-.1, h+.0002), (B+.1, 2.70, h+.1), K.material('mk_ceiling', (.80, .80, .79), .8)),
             K.box('skirting', (-1.68, 2.567, ground+.0004), (.60, 2.5798, ground+.09), panel)]
    slab = K.extrude('counter',
                     K.subdivide([(X, .780), (X, -.585), (-.90, -.585), (-.90, S+.0202), (B-.0202, S+.0202), (B-.0202, .780)][::-1], .3),
                     top-.038, top, grey, .0020, 2)
    K.box_uv(slab, .55)
    for d in slab.data.uv_layers['UVMap'].data:
        d.uv = d.uv[1], d.uv[0]
    parts += [slab, K.box('splash_back', (B-.0200, S+.0004, top-.03), (B-.0002, .780, top+.110), panel, .001, 1),
              K.box('splash_side', (-.90, S+.0002, top-.03), (B-.0204, S+.0198, top+.095), panel, .001, 1)]
    # open shelf below: white boards, two microwaves
    z1 = top-.0384
    parts += [K.box('end_panel', (X+.012, .560, ground+.0004), (B-.0204, .775, z1), panel),
              K.box('shelf_back', (1.05, -.560, ground+.0004), (1.07, .5598, z1), inner),
              K.box('corner_post', (X+.012, -.5835, ground+.0004), (1.0498, -.5604, z1), panel)]
    for i, y in enumerate((.538, -.090, -.5600)):
        parts.append(K.box(f'upright_{i}', (X+.016, y, ground+.0004), (1.0498, y+.0215, z1), inner, .001, 1))
    for j, (a, b) in enumerate(((-.0680, .5375), (-.5380, -.0905))):
        for i, z in enumerate((-.215, -.555)):
            parts.append(K.box(f'board_{j}_{i}', (X+.016, a, z-.020), (1.0498, b, z), inner, .001, 1))
        w = b-a
        c0, c1, z0, z2 = a+.05, a+.05+min(.46, w-.07), -.2146, .030
        parts += [K.box(f'oven_{j}', (X+.045, c0, z0), (.98, c1, z2), K.material('mk_oven', (.10, .10, .10), .35), .004, 2),
                  K.box(f'oven_glass_{j}', (X+.0405, c0+.115, z0+.022), (X+.0446, c1-.012, z2-.018), dark, .001, 1),
                  K.box(f'oven_keys_{j}', (X+.0405, c0+.012, z0+.022), (X+.0446, c0+.100, z2-.018), K.material('mk_keys', (.045, .045, .048), .3), .001, 1),
                  K.box(f'oven_trim_{j}', (X+.0405, c0+.012, z2-.0150), (X+.0446, c1-.012, z2-.006), steel, .001, 1)]
    # second counter along the side wall: drawers
    y, z = -.600, (z1-.002, -.073, -.252, -.720)
    parts.append(K.box('drawer_body', (-.88, -1.55, ground+.09), (X-.006, y-.0202, z1), panel))
    for i, (a, b) in enumerate(((.012, .528), (-.520, .008))):
        for j in range(3):
            parts += [K.box(f'drawer_{i}_{j}', (a, y-.020, z[j+1]+.002), (b, y, z[j]-.002), K.material('mk_front', (.62, .615, .61), .4), .001, 1),
                      _pull(f'drawer_pull_{i}_{j}', ((a+b)/2-.075, (a+b)/2+.075), y, z[j]-(.045 if j == 0 else .058), steel)]
    # cupboards above it
    parts += [K.box('cupboard', (-.90, S+.0002, .632), (B-.0004, -1.275, h-.001), white)]
    for i, (a, b) in enumerate(((.92, 1.372), (.465, .917), (.010, .462), (-.445, .007))):
        parts += [K.box(f'cupboard_door_{i}', (a, -1.2748, .635), (b, -1.255, h-.004), white, .001,
                        1), _along(f'cupboard_pull_{i}', (a+.035 if i % 2 == 0 else b-.045),
                        (a+.045 if i % 2 == 0 else b-.035), -1.2549, -1.226, .69, .86, steel, .004)]
    # fridge, dark side, with rolls of paper on top
    parts += [K.box('fridge', (.700, .815, ground+.02), (1.345, 1.640, .872), black, .006, 2),
              K.box('fridge_door', (.640, .815, ground+.03), (.6995, 1.640, .868), K.material('mk_fridge', (.30, .30, .30), .35, .7), .008, 2)]
    paper, green = K.material('mk_paper', (.86, .86, .85), .9), K.material('mk_green', (.05, .28, .12), .5)
    for i, (x, y, r, hh, m) in enumerate(((.86, .92, .060, .28, paper), (.99, .92, .060, .28, paper), (.80, .98, .055, .24, paper))):
        parts.append(K.move(K.revolve(f'roll_{i}', [(0, 0), (r, 0), (r, hh), (.02, hh), (0, hh)], m, 36), (x, y, .8725)))
    parts += [K.box('pack', (1.06, .84, .8725), (1.33, 1.05, 1.24), green, .03, 3),
              K.box('pack_2', (.70, 1.08, .8725), (1.00, 1.40, 1.22), K.material('mk_pack', (.70, .74, .72), .6), .03, 3)]
    lamp = K.material('mk_lamp', (1., .99, .97), .5, emit=15.)
    for i, (x, yy) in enumerate(((.75, -.45), (.75, 1.0), (-.6, .3))):
        parts.append(K.box(f'lamp_{i}', (x-.60, yy-.09, h-.03), (x+.60, yy+.09, h-.0005), lamp))
    return K.cut_up(parts)


def _lump(name, outline, z, mat, seed, folds=5, size=.42):
    """Soft heap of cloth on z = 0: rounded outline, its top in shallow folds."""
    r = np.random.default_rng(seed)
    P = np.array(K.smooth([(*p, 0) for p in outline], 7, closed=True))[:, :2]
    c, loops, a = P.mean(0), [], r.uniform(0, 2*pi, 3)
    for f, g in ((1., 0.), (1.015, .20), (.99, .55), (.92, .86), (.76, 1.), (.52, 1.04), (.26, .98)):
        q = c+(P-c)*f
        wave = 1+.16*np.sin(folds*2*pi*(q[:, 0]-c[0])/.25+a[0])*np.cos(folds*pi*(q[:, 1]-c[1])/.25+a[1])
        loops.append([(x, y, max(z*g*w, 0)) for (x, y), w in zip(q, wave)])
    ob = K.loft(name, loops, mat)
    lo = P.min(0)
    return K.fit_uv(ob, tuple(lo), (lo[0]+size, lo[1]+size*.6))


def _breadboard(path):
    """Black plate with a grid of threaded holes, 25 mm apart; one repeat is 100 mm."""
    f = K.TEX/path
    if not f.exists():
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (256, 256), (17, 17, 18))
        d = ImageDraw.Draw(im)
        for i in range(4):
            for j in range(4):
                x, y = 32+64*i, 32+64*j
                d.ellipse([x-8, y-8, x+8, y+8], fill=(3, 3, 3), outline=(38, 38, 40))
        im.save(f)
    return f


@K.model
def black_cart(ground=-.81):
    """The black cart the arm stands on at z = 0: breadboard, steel plate under the base, clamps with orange grips at the front edge, legs."""
    black, steel = K.material('cart_black', (.020, .020, .021), .5), K.material('cart_steel', (.55, .55, .54), .3, .85)
    orange = K.material('cart_orange', (.80, .14, .02), .45)
    top = K.box('cart_top', (-.690, -.320, -.045), (.195, .330, -.0202),
                K.material('cart_board', rough=.45, image=_breadboard(K.TEX/'cart_breadboard.jpg')), .002, 1)
    K.box_uv(top, .1)
    parts = [top, K.box('cart_plate', (-.190, -.130, -.0200), (.110, .130, -.0006), steel, .002, 1),
             K.box('cart_frame', (-.670, -.300, -.100), (.170, .310, -.0452), black, .003, 1),
             K.box('cart_low', (-.640, -.270, ground+.120), (.140, .280, ground+.140), black, .003, 1)]
    for i, (x, y) in enumerate(((-.660, -.290), (-.660, .260), (.120, -.290), (.120, .260))):
        parts.append(K.box(f'cart_leg_{i}', (x, y, ground+.0004), (x+.040, y+.040, -.1002), black, .002, 1))
    for i, y in enumerate((-.270, -.150, .150)):
        parts += [K.box(f'clamp_{i}', (.120, y, -.0200), (.235, y+.030, -.004), black, .003, 1),
                  K.box(f'clamp_grip_{i}', (.060, y+.004, -.0200), (.1198, y+.026, -.006), orange, .003, 1),
                  K.box(f'clamp_foot_{i}', (.2002, y+.004, -.090), (.225, y+.026, -.0202), black, .003, 1)]
    return K.cut_up(parts)


@K.model
def frying_counter_things():
    """Everything on the counters that stays where it is, in the arm's frame, z = 0 on the counter: towels, white plates with mills, spray bottle, boxes, yellow bowl, organiser, glasses on a mat, bottles, toaster."""
    white, steel = K.material('mt_white', (.86, .86, .84), .35), K.material('mt_steel', (.60, .59, .57), .22, .9)
    black = K.material('mt_black', (.018, .018, .02), .35)
    clear, red = K.material('mt_clear', (.60, .62, .62), .10), K.material('mt_red', (.58, .03, .012), .2)
    yellow = K.material('mt_yellow', (.72, .68, .16), .3)
    blue, wood = K.material('mt_blue', (.03, .10, .42), .35), K.material('mt_tray', (.16, .15, .15), .6)
    parts, up = [], .0002

    def put(ob, x, y, z=0., yaw=0.):
        parts.append(K.move(ob, (x, y, z+up), (0, 0, yaw)))

    def plate(name, r, h=.020):
        return K.revolve(name, [(0, .0015), (r*.55, .0015), (r*.57, 0), (r*.62, 0), (r*.75, h*.55), (r-.001, h-.002),
                                (r, h-.001), (r-.0015, h), (r*.74, h*.72), (r*.60, .0060), (0, .0060)], white, 72)
    red_stripes = K.material('mt_towel_red', rough=.95, image=_towel_picture('cart_towel_d.jpg', (.70, .12, .13), .19, 9))
    blue_stripes = K.material('mt_towel_blue', rough=.95, image=_towel_picture('cart_towel_e.jpg', (.13, .33, .66), .115, 10))
    put(_lump('towel_pan', [(1.018, -.254), (.950, -.330), (.884, -.400), (.815, -.470), (.775, -.520), (.812, -.570),
                            (.868, -.525), (.938, -.452), (1.010, -.372), (1.072, -.300),
                            (1.055, -.255)], .026, red_stripes, 4), 0, 0)
    put(_lump('towel_blue', [(.880, .235), (.905, .400), (1.050, .405), (1.100, .340), (1.095, .200), (.990, .195)], .038, blue_stripes, 5, 3), 0, 0)
    put(_lump('towel_red', [(.590, .660), (.640, .735), (.760, .700), (.800, .580), (.740, .545), (.630, .575)], .022, red_stripes, 6), 0, 0)
    put(plate('plate_big', .126, .024), 1.0730, -.4366)
    put(plate('plate_small', .117, .020), 1.198, -.238)
    for i, (x, y) in enumerate(((1.228, -.200), (1.212, -.284))):
        put(K.revolve(f'mill_{i}', [(0, 0), (.0225, 0), (.0235, .002), (.0215, .060), (.0205, .062), (.0215, .064),
                                    (.0205, .200), (.0190, .212), (.0120, .220), (0, .221)], steel, 36), x, y, .0062)
        K.paint(parts[-1], black, lambda c, n: .012 < c.z < .066)
    put(K.revolve('pepper', [(0, 0), (.021, 0), (.021, .086), (.019, .088), (0, .088)], black, 28), 1.136, -.226, .0062)
    # spray bottle
    b = K.revolve('spray',
                  [(0, 0), (.042, 0), (.045, .004), (.045, .110), (.036, .150), (.016, .185), (.014, .205), (0, .205)],
                  K.material('mt_bottle', (.72, .75, .78), .3), 40)
    K.paint(b, K.material('mt_label', (.10, .22, .34), .5), lambda c, n: .025 < c.z < .105 and n.x < -.1)
    put(b, 1.262, -.012)
    put(K.revolve('spray_neck', [(0, .2055), (.017, .2055), (.013, .235), (.010, .285), (0, .285)], black, 24), 1.262, -.012)
    put(K.move(K.box('spray_head', (-.060, -.013, .2855), (.035, .013, .318), black, .010, 2), rot=(0, 0, 115)), 1.262, -.012)
    put(K.revolve('beaker', [(0, 0), (.034, 0), (.042, .112), (.0400, .112), (.033, .004), (0, .004)], clear, 40), 1.195, -.078)
    # boxes against the wall
    kit = K.box('aid_kit', (-.022, -.120, 0), (.022, .120, .135), white, .010, 2)
    put(kit, 1.318, .245, 0, 2)
    r_ = K.material('mt_cross', (.70, .05, .03), .5)
    for i, (y0, y1, z0, z1) in enumerate(((.060, .095, .066, .076), (.0725, .0825, .0535, .0885), (-.085, .040, .082, .092), (-.085, .045, .062, .072))):
        put(K.box(f'aid_print_{i}', (-.0226, y0, z0), (-.0221, y1, z1), r_), 1.318, .245, 0, 2)
    salt = K.box('salt_box', (-.030, -.055, 0), (.030, .055, .185), K.material('mt_salt', (.78, .78, .76), .6), .002, 1)
    K.paint(salt, K.material('mt_salt_low', (.12, .26, .45), .6), lambda c, n: c.z < .002)
    put(salt, 1.310, .085, 0, 4)
    put(K.box('salt_low', (-.0306, -.052, .003), (-.0301, .052, .045), blue), 1.310, .085, 0, 4)
    put(K.revolve('bowl_yellow', [(0, .002), (.034, .002), (.036, 0), (.040, 0), (.062, .030), (.078, .078), (.080, .082),
                                  (.077, .082), (.060, .034), (.036, .006), (0, .005)], yellow, 56), 1.160, .262)
    can = K.revolve('can_blue', [(0, 0), (.027, 0), (.027, .094), (0, .094)], blue, 32)
    put(can, 1.155, .150)
    put(K.revolve('can_lid', [(0, .0942), (.0265, .0942), (.0265, .102), (0, .102)], white, 32), 1.155, .150)
    # organiser tray with paper rolls
    tray = K.box('tray', (1.190, .345, 0), (1.350, .770, .070), wood, .002, 1)
    for i, (a, b_) in enumerate(((.353, .480), (.488, .620), (.628, .762))):
        K.cut(tray, K.box(f'tray_{i}', (1.198, a, .008), (1.342, b_, .1), wood))
    put(tray, 0, 0)
    paper = K.material('mt_paper', (.86, .86, .85), .9)
    put(K.revolve('roll_up', [(0, 0), (.054, 0), (.054, .272), (.018, .272), (0, .272)], paper, 40), 1.285, .425, .0082)
    put(K.move(K.revolve('roll_down', [(0, 0), (.052, 0), (.052, .25), (.018, .25), (0, .25)], paper, 40), (0, 0, 0), (-90, 0, 0)), 1.262, .505, .1225)
    # measuring jug, spoons
    jug = K.revolve('jug', [(0, 0), (.048, 0), (.050, .002), (.060, .103), (.0625, .105), (.0585, .105), (.047, .005), (0, .005)], clear, 48)
    put(jug, 1.030, .515)
    put(K.sweep('jug_ear',
                K.smooth([(.0565, 0, .094), (.096, 0, .092), (.100, 0, .066), (.086, 0, .028), (.0500, 0, .020)], 5),
                K.rounded_rect((-.009, -.003), (.009, .003), .002, 3), clear, (0, 1, 0)), 1.030, .515, 0, 150)
    for i, (x, y, w) in enumerate(((.880, .452, -60), (.935, .470, 20))):
        put(K.revolve(f'spoon_{i}',
                      [(0, .001), (.012, .003), (.022, .012), (.0245, .021), (.0230, .021), (.0205, .013), (.011, .0045), (0, .003)],
                      steel, 32), x, y)
    put(K.sweep('spoon_wire',
                K.smooth([(.858, .455, .0180), (.800, .440, .0060), (.765, .462, .0030), (.790, .492, .0030), (.861, .478, .0165)], 5),
                K.circle(.0018, 8), steel, (0, 0, 1)), 0, 0)
    # glasses upside down on a mat
    put(K.extrude('mat',
                  [(1.205, -.475), (1.335, -.475), (1.335, -1.150), (1.095, -1.150), (1.095, -.600), (1.200, -.560)][::-1],
                  0, .003, K.material('mt_mat', (.70, .62, .30), .9), .001, 1), 0, 0)
    for i, (x, y, r, h) in enumerate(((1.215, -.640, .052, .235), (1.180, -.790, .052, .225), (1.270, -.960, .045, .200))):
        put(K.revolve(f'jar_{i}',
                      [(0, h-.006), (r*.7, h-.006), (r*.9, h-.012), (r, .006), (r, 0), (r+.003, 0), (r+.003, .008), (r*.95, h-.006), (r*.75, h), (0, h)],
                      clear, 40), x, y, .0032)
    put(K.revolve('glass', [(0, .078), (.030, .078), (.036, 0), (.038, 0), (.0325, .082), (0, .082)], clear, 36), 1.295, -.520, .0032)
    for i, (x, y) in enumerate(((1.280, -1.300), (1.190, -1.280))):
        put(K.revolve(f'wine_{i}', [(0, 0), (.037, 0), (.038, .003), (.038, .180), (.030, .205), (.015, .225), (.0145, .290), (0, .290)], black, 32), x, y)
        put(K.revolve(f'wine_label_{i}', [(.0382, .045), (.0386, .045), (.0386, .125), (.0382, .125)], white, 32), x, y)
    put(K.box('coffee', (1.040, -1.560, 0), (1.250, -1.390, .385), black, .015, 3), 0, 0)
    put(K.revolve('tumbler', [(0, 0), (.030, 0), (.034, .150), (.033, .172), (0, .172)], blue, 32), .590, -1.440)
    put(K.box('toaster', (-.060, -1.330, .012), (.230, -1.100, .195), steel, .025, 4), 0, 0)
    for i, x in enumerate((.000, .150)):
        put(K.box(f'toaster_slot_{i}', (x, -1.0995, .070), (x+.018, -1.0965, .165), black, .001, 1), 0, 0)
    put(K.revolve('plate_red',
                  [(0, .002), (.075, .002), (.077, 0), (.083, 0), (.105, .012), (.133, .018), (.1315, .020), (.104, .0155), (.080, .006), (0, .006)],
                  red, 72), .020, -.800)
    return parts
