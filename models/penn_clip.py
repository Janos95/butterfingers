"""A clip to hang on a peg, in an open-plan office (DROID PennPAL+acda9df3+2023-08-16-17h-13m-27s): a big blue spring clip, a black tree of flat metal pegs on a wooden foot, and the grey table with all that lies on it.

x, y of the table and the room are the robot's, z = 0 is the table's top. Measured by the calibration chessboard on the table (40 mm squares) in twelve wrist pictures and both room cameras."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T

GROUND = -.735


@K.model
def spring_clip(thick=.0260):
    """Big blue spring clip, shut, lying on its side: x from the loop's tip (0) over the pin (.067) to the ends of the handles, y across. Its spring is two rings of wire, 55 mm wide, that stick out on both sides; the jaws
    take it by them. Jaws, handles and spring are one stiff piece here: nothing opens it."""
    blue, wire = K.material('clip_sky', (.04, .56, .74), .38), K.material('clip_wire', (.72, .73, .74), .25, .9)
    half = [(0, 0), (.0008, .0035), (.004, .0085), (.010, .0140), (.018, .0182), (.028, .0198), (.038, .0188),
            (.048, .0155), (.056, .0128), (.062, .0117), (.067, .0118)]
    leg = [(.074, .0142), (.095, .0255), (.1205, .0390), (.1238, .0372), (.1246, .0335), (.099, .0192), (.088, .0118), (.084, .0062)]
    up = K.smooth(half, 3)+leg
    ring = up+[(.0820, 0)]+[(x, -y) for x, y in up[:0:-1]]
    clip = K.extrude('spring_clip', ring[::-1], 0, thick, blue, .0006, 2)
    eye = [(.0066, 0), (.0080, .0040), (.0130, .0090), (.0200, .0122), (.0280, .0130), (.0370, .0120), (.0460, .0092), (.0540, .0050), (.0612, 0)]
    eye = K.smooth(eye, 3)
    eye = eye+[(x, -y) for x, y in eye[-2:0:-1]]
    K.cut(clip, K.extrude('eye', eye[::-1], -.01, thick+.01, blue))
    K.cut(clip, K.move(K.box('pin', (-.0017, -.0017, -.01), (.0017, .0017, thick+.01), K.material('clip_hole', (.01, .10, .14), .6), .0010, 2), (.067, 0, 0)))
    n = 48
    rings = []
    for i, z in enumerate((.0075, .0185)):
        path = [(.0750+.0263*cos(2*pi*k/n), .0263*sin(2*pi*k/n), z) for k in range(n)]
        rings.append(_ring(f'wire_{i}', path, .0012, wire))
    return [clip, *rings]


def _ring(name, path, r, mat, m=8):
    """A closed hoop of round wire along a flat, closed path."""
    c = np.mean(path, 0)
    prof = []
    R = float(np.linalg.norm(np.array(path[0])-c))
    ob = K.revolve(name, [(R+r*cos(2*pi*k/m), r*sin(2*pi*k/m)) for k in range(m)], mat, len(path))
    return K.move(ob, tuple(c))


@K.model
def black_peg_tree(foot=.0825, thick=.0130, lean=(.0150,
        .0140), height=.494, pairs=((.1625, 126., .0760, .0385, .0770, .0450), (.2693, 110.8, .0800, .0320, .0698, .0436),
        (.3668, 141.6, .0755, .0320, .0755, .0320), (.4623, 86.1, .0950, .0300, .0950, .0300))):
    """Peg tree: round wooden foot, black pole that leans a little, four pairs of flat black pegs bent up like a V, a flat ring on top. pairs: (height where they cross the pole, direction in degrees, reach and rise of the peg that way, reach and rise of the one opposite)."""
    wood, black = K.material('walnut_foot', rough=.45, image=_walnut(K.TEX/'walnut_foot.jpg')), K.material('peg_black', (.022, .022, .025), .5)
    disc = K.box_uv(K.revolve('foot', [(0, 0), (foot-.0015, 0), (foot, .0015), (foot, thick-.0025), (foot-.0025, thick), (0, thick)], wood, 72), .17)
    at = lambda z: np.array([lean[0]*z, lean[1]*z, z])
    sec = K.rounded_rect((-.0080, -.0080), (.0080, .0080), .0045, 4)
    parts = [disc, K.sweep('pole', [tuple(at(z)) for z in (thick+.0002, .15, .30, height-.036)], sec, black)]
    for i, (z, az, *ends) in enumerate(pairs):
        a = radians(az)
        out, side = np.array([cos(a), sin(a), 0]), np.array([-sin(a), cos(a), 0])
        for s, reach, rise in ((1, *ends[:2]), (-1, *ends[2:])):
            # A flat strip, 9 mm wide and 2.4 mm thick, its end round; points every 5 mm.
            loops = []
            for u in [*np.linspace(.0060, reach-.0045, 15), reach-.0022, reach-.0006, reach]:
                w = .0045*np.sqrt(max(0., 1-(max(0., u-(reach-.0045))/.0045)**2))*.97+.0006
                m = at(z)+s*out*u+np.array([0, 0, rise*u/reach])
                loops.append([tuple(m+side*p+np.array([0, 0, q])) for p, q in ((-w, -.0012), (0, -.0012), (w, -.0012), (w, .0012), (0, .0012), (-w, .0012))])
            parts.append(K.loft(f'peg_{i}_{"ab"[s < 0]}', loops, black))
    hoop = K.revolve('hoop', [(.0155, -.0045), (.0170, -.0045), (.0170, .0045), (.0155, .0045)], black, 32)
    c = at(height-.0190)
    parts.append(K.move(K.move(hoop, (0, 0, 0), (90, 0, 40)), tuple(c)))
    return parts


def _walnut(path):
    n = 1024
    grain, flame = T._noise(n, n, (5, 190), 21), T._noise(n, n, (4, 14), 22)
    return T._save(path, T._mix([.060, .032, .018], [.260, .150, .080], np.clip(.55*flame+.45*grain, 0, 1)))


def _chess(path):
    """Calibration sheet, 279 x 216 mm: 6 x 4 squares of 40 mm."""
    k = 4
    a = np.full((216*k, 279*k, 3), .90)
    for j in range(6):
        for i in range(4):
            if (i+j) % 2:
                x, y = 279/2-120+40*j, 216/2-80+40*i
                a[round(y*k):round((y+40)*k), round(x*k):round((x+40)*k)] = .075
    return T._save(path, a[::-1])


def _tags(path, seed):
    """Calibration sheet, 279 x 216 mm, with 5 x 4 square marks of 35 mm; the bits are made up."""
    k, r = 4, np.random.default_rng(seed)
    a = np.full((216*k, 279*k, 3), .90)
    s = 35*k//8
    for j in range(5):
        for i in range(4):
            x, y = round((24+45.5*j)*k), round((20+45.5*i)*k)
            bits = np.zeros((8, 8))
            bits[1:7, 1:7] = r.random((6, 6)) > .5
            a[y:y+8*s, x:x+8*s] = np.kron(np.where(bits > 0, .90, .03), np.ones((s, s)))[..., None]
    for j in range(6):
        for i in range(5):
            x, y = round((24-10.5+45.5*j)*k), round((20-10.5+45.5*i)*k)
            a[max(y, 0):y+42, max(x, 0):x+42] = .03
    return T._save(path, a[::-1])


def _print(path, seed, tone=.90):
    """A printed sheet: lines of grey print, nothing to be read."""
    r = np.random.default_rng(seed)
    a = np.full((864, 1116, 3), tone)
    for y in range(90, 780, 46):
        x = 90
        while x < 1020 and r.random() < .93:
            w = int(r.integers(14, 70))
            a[y:y+9, x:min(x+w, 1030)] = .55
            x += w+12
    return T._save(path, a)


def _box_print(path, one, two, step, curl):
    n = 512
    y, x = np.mgrid[0:n, 0:n]
    if curl:
        s = np.sin(x/step+2.2*np.sin(y/step*1.1))*np.cos(y/step-1.7*np.sin(x/step*.8)) > .25
    else:
        s = ((x+y) % step < 5) | ((x-y) % step < 5) | (np.maximum(abs((x+y) % step-step/2), abs((x-y) % step-step/2)) < step*.27)
    return T._save(path, np.where(s[..., None], one, two))


@K.model
def bow_handle_table():
    """Grey office table, 0.72 m deep and 1.8 m long, and what lies flat or stays on it: a chessboard sheet, two sheets of square marks, papers, a yellow note, a grey board with a ball, bowl, boxes and mugs, a heap of thin
    red plastic, a pink tissue box, a strap with a badge. Nothing of this moves."""
    top, edge = K.material('bow_handle_table', (.40, .40, .395), .38), K.material('penn_edge', (.22, .22, .22), .5)
    leg = K.material('leg_grey', (.35, .35, .36), .4, .6)
    yaw = -4.
    a = radians(yaw)
    ux, uy = np.array([cos(a), sin(a)]), np.array([-sin(a), cos(a)])                     # over the table's depth and along it
    P = np.array([1.153, .600])                                                         # its far left corner
    at = lambda u, v: tuple(P-ux*u-uy*v)
    parts = [K.extrude('table', [at(0, 0), at(.72, 0), at(.72, 1.80), at(0, 1.80)][::-1], -.028, 0, top, .002, 2)]
    for i, (u, v) in enumerate(((.08, .12), (.64, .12), (.64, 1.68), (.08, 1.68))):
        x, y = at(u, v)
        parts.append(K.move(K.box(f'leg_{i}', (-.025, -.025, GROUND+.0003), (.025, .025, -.0283), leg), (x, y, 0), (0, 0, yaw)))
    # Flat sheets: one over the other by .1 mm each.
    def sheet(name, x, y, rot, image, z=.0002, size=(.279, .216), h=.0003, rough=.8):
        w, d = size[0]/2, size[1]/2
        s = K.box(name, (-w, -d, z), (w, d, z+h), K.material(name, rough=rough, image=image))
        parts.append(K.move(K.fit_uv(s, (-w, -d), (w, d)), (x, y, 0), (0, 0, rot)))
    sheet('chess_sheet', .7902, -.1196, -2.8, _chess(K.TEX/'penn_chess.png'))
    sheet('tag_sheet_a', .972, .440, 92.5, _tags(K.TEX/'penn_tags_a.png', 1))
    sheet('tag_sheet_b', .725, .553, 72.5, _tags(K.TEX/'penn_tags_b.png', 2))
    sheet('paper_a', .795, .205, 118., _print(K.TEX/'penn_paper_a.png', 3))
    sheet('paper_b', .812, .222, 110., _print(K.TEX/'penn_paper_b.png', 4), z=.0006)
    sheet('paper_c', .535, .320, 52., _print(K.TEX/'penn_paper_c.png', 5, .80), z=.0002, size=(.250, .200))
    tape = K.material('masking_pale', (.72, .69, .44), .7)
    for i, (x, y, r) in enumerate(((.932, -.018, 40), (.676, -.016, -40), (.938, -.232, -30), (.655, -.232, 30))):
        parts.append(K.move(K.box(f'tab_{i}', (-.020, -.011, .0006), (.020, .011, .0009), tape), (x, y, 0), (0, 0, r)))
    note = K.material('note_yellow', (.80, .70, .10), .8)
    parts += [K.move(K.box('note', (-.038, -.038, .0006), (.0, .038, .0011), note), (.985, .193, 0), (0, 0, 32)),
              K.move(K.move(K.box('note_flap', (0, -.038, 0), (.038, .038, .0006), note), (0, 0, .0007), (0, -9, 0)), (.985, .193, 0), (0, 0, 32))]
    # Pink tissue box with its dark opening, and the small black box beside it.
    pink = K.material('tissue_pink', rough=.55, image=_box_print(K.TEX/'tissue_pink.jpg', [.62, .30, .40], [.50, .20, .29], 46, False))
    film = K.material('tissue_film', (.02, .02, .022), .12)
    parts.append(K.box_uv(K.move(K.box('tissue_pink', (-.056, -.056, .0012), (.056, .056, .127), pink, .002, 2), (.838, .385, 0), (0, 0, -3)), .12))
    parts.append(K.move(K.extrude('film_pink', K.oval(0, 0, .028, .038, .038), .1272, .1278, film), (.838, .385, 0), (0, 0, 40)))
    parts.append(K.move(K.box('black_box', (-.022, -.017, .0014), (.022, .017, .030), K.material('penn_black', (.02, .02, .022), .5), .003, 2),
                        (.742, .400, 0), (0, 0, 25)))
    # The strap and the badge.
    strap = K.material('strap_black', (.018, .018, .022), .8)
    way = K.smooth([(.462, .175), (.500, .235), (.560, .285), (.600, .296), (.645, .262), (.662, .215), (.640, .196), (.605, .215), (.585, .262)], 5)
    parts.append(K.sweep('strap', [(x, y, .0040+.0004*i/len(way)) for i, (x, y) in enumerate(way)],
                         [(-.0008, -.0070), (.0008, -.0070), (.0008, .0070), (-.0008, .0070)], strap, up=(0, 0, 1)))
    parts.append(K.move(K.box('badge', (-.043, -.027, .0002), (.043, .027, .0022), K.material('badge', (.75, .76, .78), .3), .0008, 1),
                        (.440, .160, 0), (0, 0, 70)))
    # The grey board and the things on it.
    board = K.material('penn_board', (.36, .37, .38), .35)
    b = [(.434, -.236), (.990, -.316), (.945, -.690), (.392, -.660)]
    parts.append(K.extrude('board', b[::-1], .0003, .0060, board, .0008, 1))
    parts.append(K.extrude('board_edge',
                           [(x, y) for x, y in ((.434, -.2354), (.990, -.3154), (.990, -.3142), (.434, -.2342))], .0004,
                           .0058, K.material('board_brown', (.20, .11, .05), .7)))
    parts.append(K.move(K.revolve('ball', [(.040*sin(pi*k/16), .040-.040*cos(pi*k/16)) for k in range(17)],
                                  K.material('ball_cream', (.62, .56, .44), .8), 28), (.655, -.425, .0062)))
    shell = [(0, .0002), (.045, .0002), (.082, .036), (.084, .040), (.081, .040), (.044, .0030), (0, .0030)]
    parts.append(K.move(K.revolve('paper_bowl', shell, K.material('bowl_cream', (.66, .62, .50), .7), 36), (.560, -.560, .0062)))
    silver = K.material('tissue_silver', rough=.4, image=_box_print(K.TEX/'tissue_silver.jpg', [.52, .53, .58], [.26, .27, .31], 34, True))
    for i, (x, y, r) in enumerate(((.800, -.600, 12), (.665, -.6200, 5))):
        parts.append(K.box_uv(K.move(K.box(f'tissue_{i}', (-.056, -.056, .0062), (.056, .056, .131), silver, .002, 2), (x, y, 0), (0, 0, r)), .12))
        parts.append(K.move(K.extrude(f'film_{i}', K.oval(0, 0, .024, .036, .036), .1312, .1318, film), (x, y, 0), (0, 0, r+60)))
    white, cream = K.material('mug_white', (.74, .75, .77), .3), K.material('mug_cream', (.70, .63, .47), .35)
    mug = lambda name, r, h, mat: K.revolve(name, [(0, .0002), (r-.004, .0002), (r, .005), (r, h), (r-.004, h), (r-.004, .007), (0, .007)], mat, 32)
    parts += [K.move(mug('mug_white', .041, .085, white), (1.040, -.420, 0)),
              K.move(mug('mug_cream', .042, .095, cream), (.470, -.745, 0)),
              K.move(mug('cup_white', .034, .088, white), (.985, -.640, .0062))]
    parts.append(K.move(K.sweep('handle_white',
                                K.smooth([(.0405, 0, .068), (.062, 0, .064), (.066, 0, .045), (.058, 0, .026), (.0405, 0, .022)], 4),
                                K.circle(.0045, 8), white, up=(0, 1, 0)), (1.040, -.420, 0), (0, 0, 60)))
    parts.append(K.move(K.sweep('handle_cream',
                                K.smooth([(.0415, 0, .078), (.066, 0, .074), (.070, 0, .050), (.060, 0, .026), (.0415, 0, .022)], 4),
                                K.circle(.0055, 8), cream, up=(0, 1, 0)), (.470, -.745, 0), (0, 0, 215)))
    parts.append(K.move(K.revolve('fluff', [(.034*sin(pi*k/12)*(1+.06*(k % 2)), .034-.034*cos(pi*k/12)) for k in range(13)],
                                  K.material('fluff_orange', (.85, .22, .01), .95), 18), (.905, -.500, .0062)))
    bark = K.material('penn_bark', rough=.95, image=_bark(K.TEX/'penn_bark.jpg'))
    for i, (p, r) in enumerate(((((1.010, -.262, .013), (1.045, -.330, .016), (1.075, -.430, .014), (1.120, -.560, .014)), .0105),
                                (((1.080, -.285, .019), (1.085, -.350, .024), (1.112, -.440, .023), (1.130, -.560, .020)), .0190))):
        sec = [(r*(1+.13*sin(3*q))*cos(q), r*(1+.13*sin(3*q))*sin(q)) for q in (2*pi*k/12 for k in range(12))]
        parts.append(K.box_uv(K.sweep(f'stick_{i}', K.smooth(p, 5), sec, bark, up=(0, 0, 1)), .08))
    parts.append(K.move(K.revolve('holder', [(.021, .0002), (.026, .0002), (.026, .026), (.021, .026)], K.material('penn_black', (.02, .02, .022), .5), 28),
                        (.862, -.405, .0062)))
    parts.append(K.move(K.box('holder_bar', (0, -.007, .0075), (.110, .007, .0190), K.material('penn_black', (.02, .02, .022), .5), .003, 2),
                        (.838, -.4160, 0), (0, 0, 205)))
    parts.append(_heap())
    # Its neighbour: a camera like the two that filmed, on a bent black stalk.
    black, metal = K.material('penn_black', (.02, .02, .022), .5), K.material('camera_silver', (.55, .56, .58), .3, .7)
    parts.append(K.move(K.box('cam_foot', (-.018, -.018, .0008), (.018, .018, .030), black, .004, 2), (1.120, .415, 0)))
    parts.append(K.sweep('cam_stalk',
                         K.smooth([(1.120, .415, .0302), (1.150, .430, .140), (1.215, .460, .270), (1.225, .468, .3700)], 6),
                         K.circle(.0065, 10), black, up=(0, 1, 0)))
    parts.append(K.move(K.box('camera', (-.0165, -.0875, -.0150), (.0165, .0875, .0150), metal, .012, 3), (1.225, .468, .3900), (0, 8, 20)))
    return parts


def _bark(path):
    n = 512
    return T._save(path, T._mix([.10, .065, .040], [.34, .24, .16], np.clip(.6*T._noise(n, n, (10, 60), 31)+.4*T._noise(n, n, (60, 50), 32), 0, 1)))


def _heap():
    """Thin red plastic film, crumpled: a flat heap with folds, stiff."""
    r = np.random.default_rng(8)
    red = K.material('film_red', (.86, .055, .012), .22)
    out = [(.785, -.222), (.700, -.190), (.640, -.165), (.628, -.215), (.632, -.300), (.660, -.385), (.720, -.372),
           (.790, -.352), (.828, -.330), (.812, -.270)]
    ring = np.array(K.smooth([(*p, 0) for p in out], 4, closed=True))[:, :2]
    c = ring.mean(0)
    n = len(ring)
    bump = 1+.35*np.interp(np.arange(n), np.linspace(0, n, 14), r.uniform(-1, 1, 14))
    loops = []
    for f, h in ((1., .0066), (.99, .0110), (.86, .0230), (.66, .0330), (.42, .0390), (.18, .0430)):
        jag = 1+(.05*r.standard_normal(n) if f < .95 else 0)
        loops.append([(*(c+(p-c)*f), h if f > .98 else .0110+(h-.0110)*b*j) for p, b, j in zip(ring, bump, np.broadcast_to(jag, n))])
    return K.loft('red_film', loops, red)


@K.model
def grey_tape_roll(r=.0515, core=.0390, height=.0480):
    """Roll of grey cloth tape on a pale core, lying on its side."""
    tape, pale = K.material('duct_grey', (.27, .27, .26), .45), K.material('duct_core', (.56, .52, .45), .8)
    ring = K.revolve('grey_tape_roll', [(core, 0), (r-.0010, 0), (r, .0010), (r, height-.0010), (r-.0010, height), (core, height)], tape, 48)
    return [K.paint(ring, pale, lambda c, n: np.hypot(c.x, c.y) < core+.0004)]


@K.model
def lidded_paper_cup(foot=.0290, rim=.0400, height=.095):
    """White paper cup with a black lid, shut."""
    white, black = K.material('cup_paper', (.74, .74, .72), .6), K.material('cup_lid', (.022, .022, .024), .4)
    cup = K.revolve('lidded_paper_cup', [(0, 0), (foot, 0), (rim, height), (0, height)], white, 48)
    lid = K.revolve('cup_lid', [(0, height+.0002), (rim+.0010, height+.0002), (rim+.0032, height-.0040),
                                (rim+.0040, height-.0040), (rim+.0040, height+.0040), (rim, height+.0090),
                                (rim-.0020, height+.0180), (rim-.0050, height+.0180), (rim-.0070, height+.0140),
                                (0, height+.0140)], black, 48)
    return [cup, lid]


@K.model
def red_steel_flask():
    """Red steel drinking bottle with a black cap and its loop."""
    red, black = K.material('flask_red', (.55, .035, .010), .22, .6), K.material('penn_black', (.02, .02, .022), .5)
    body = K.revolve('red_steel_flask', [(0, 0), (.0330, 0), (.0360, .0030), (.0365, .0700), (.0335, .0950), (.0340, .1200),
            (.0365, .1450), (.0350, .1620), (.0230, .1840), (.0200, .1900), (0, .1900)], red, 48)
    cap = K.revolve('flask_cap', [(0, .1902), (.0220, .1902), (.0220, .2150), (.0180, .2200), (0, .2200)], black, 36)
    return [body, cap, K.sweep('flask_loop',
                               K.smooth([(-.013, 0, .2190), (-.014, 0, .2380), (0, 0, .2460), (.014, 0, .2380), (.013, 0, .2190)], 4),
                               K.circle(.0035, 8), black, up=(0, 1, 0))]


@K.model
def bow_handle_office(light=16., day=2.0, g=GROUND, h=2.35):
    """Open-plan office around the table: dark carpet, a second grey table with blue chairs, a white board, pillars, lockers, desks, bright windows far off."""
    M, B = K.material, K.box
    carpet, wall = M('penn_carpet', (.13, .135, .145), .95), M('penn_wall', (.55, .55, .54), .9)
    grey, pale = M('penn_pillar', (.17, .165, .155), .9), M('penn_pale', (.60, .60, .59), .6)
    x0, x1, y0, y1 = -2.2, 13.5, -9.0, 7.5
    parts = [B('floor', (x0-.1, y0-.1, g-.08), (x1+.1, y1+.1, g), carpet),
             B('wall_far', (x1, y0-.1, g+.0003), (x1+.1, y1+.1, h), wall),
             B('wall_near', (x0-.1, y0-.1, g+.0003), (x0, y1+.1, h), wall),
             B('wall_l', (x0+.0003, y1, g+.0003), (x1-.0003, y1+.1, h), wall),
             B('wall_r', (x0+.0003, y0-.1, g+.0003), (x1-.0003, y0, h), M('penn_dark', (.045, .045, .05), .9)),
             B('ceiling', (x0-.1, y0-.1, h+.0003), (x1+.1, y1+.1, h+.08), M('penn_ceiling', (.34, .34, .34), .9))]
    sky = M('penn_day', (.70, .84, 1.), .5, emit=day)
    parts += [B(f'window_{i}', (x1-.05, y, .10), (x1-.0005, y+w, 1.90), sky) for i, (y, w) in enumerate(((-3.2, 1.6), (.8, 2.6), (4.2, 2.6)))]
    parts += [B(f'window_l{i}', (x, y1-.05, -.10), (x+w, y1-.0005, 1.75), sky) for i, (x, w) in enumerate(((-1.0, .95), (.35, 1.0), (2.6, 2.4), (6.2, 3.0)))]
    lamp = M('penn_lamp', (1., .98, .94), .5, emit=light)
    parts += [B(f'lamp_{i}', (x-.45, y-.30, h-.04), (x+.45, y+.30, h-.0005),
                lamp) for i, (x, y) in enumerate(((.6, .5), (3.2, -.8), (5.5, 3.0), (6.5, -3.5)))]
    parts += [B('pillar_a', (10.2, -1.7, g+.0003), (11.0, -.1, h-.0003), grey),
              B('pillar_b', (5.15, 5.2, g+.0003), (5.75, 5.9, h-.0003), grey),
              B('pillar_c', (10.6, -4.9, g+.0003), (11.4, -4.3, h-.0003), grey)]
    parts += [K.move(B('whiteboard', (-.03, -1.35, g+.12), (.03, 1.35, 1.25), M('penn_board_white', (.66, .67, .66), .35), .004, 1),
                     (7.0, -5.3, 0), (0, 0, 13))]
    parts += [B(f'locker_{i}{j}', (7.3+.37*i, -7.4, g+.0003+.62*j), (7.665+.37*i, -7.0, g+.618+.62*j),
                M('penn_locker', (.40, .44, .47), .5), .004, 1) for i in range(4) for j in range(3)]
    navy = M('penn_navy', (.03, .035, .13), .5)
    parts += [B('navy_tall', (7.0, 2.85, g+.0003), (7.5, 3.75, 1.15), navy, .01, 1),
              B('counter', (7.2, .4, g+.0003), (7.8, 2.6, .15), pale, .004, 1),
              B('navy_screen', (12.0, .3, g+.0003), (12.1, 1.5, 1.35), navy)]
    top, leg = M('penn_table_2', (.44, .44, .435), .3), M('leg_grey', (.35, .35, .36), .4, .6)
    for i, (x, y, w, d) in enumerate(((3.38, -.50, 1.75, 1.50),)):
        parts += [K.move(B(f'table2_{i}', (-w/2, -d/2, -.028), (w/2, d/2, 0), top, .004, 1), (x, y, 0), (0, 0, -4))]
        parts += [K.move(B(f'table2_{i}_leg{k}', (sx*(w/2-.15)-.03, sy*(d/2-.2)-.05, g+.0003), (sx*(w/2-.15)+.03, sy*(d/2-.2)+.05, -.0283), leg),
                         (x, y, 0), (0, 0, -4)) for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    for i, (x, y, r) in enumerate(((2.55, .85, 80), (3.6, .90, 95), (4.9, -.4, 0), (4.9, -1.0, 5), (3.2, -1.85, -90),
                                   (.24, 1.22, 215), (1.2, 4.0, 200), (4.3, -4.9, 90), (2.1, -4.6, 60), (8.6, .9, 180))):
        parts += [K.move(p, (x, y, 0), (0, 0, r)) for p in _chair(f'chair{i}', g)]
    oak = M('penn_oak', (.42, .24, .08), .5)
    dark = M('penn_black', (.02, .02, .022), .5)
    parts += [B('desk_a', (2.0, -6.2, -.05), (3.6, -5.4, -.01), oak, .003, 1),
              B('desk_a_l', (2.05, -6.15, g+.0003), (2.10, -5.45, -.0503), dark),
              B('desk_a_r', (3.5, -6.15, g+.0003), (3.55, -5.45, -.0503), dark),
              B('desk_b', (4.4, -6.6, -.05), (5.8, -5.9, -.01), oak, .003, 1),
              B('desk_b_l', (4.45, -6.55, g+.0003), (4.50, -5.95, -.0503), dark),
              B('desk_b_r', (5.7, -6.55, g+.0003), (5.75, -5.95, -.0503), dark),
              B('screen_a', (2.3, -6.0, .10), (2.9, -5.97, .48), M('penn_screen', (.30, .50, .60), .3, emit=.5), .004, 1),
              B('screen_a_foot', (2.55, -6.1, -.0097), (2.65, -5.92, .0997), dark),
              B('cardboard', (4.1, -5.4, g+.0003), (4.7, -4.9, -.05), M('cardboard_plain', (.42, .31, .20), .8), .003, 1)]
    # The next table to the right, with a screen seen from the side and a laptop.
    parts += [B('bench', (-.55, -2.05, -.028), (.95, -1.32, 0), top, .003, 1),
              B('bench_l', (-.50, -2.0, g+.0003), (-.45, -1.37, -.0283), leg),
              B('bench_r', (.85, -2.0, g+.0003), (.90, -1.37, -.0283), leg),
              B('monitor', (.10, -1.62, .13), (.62, -1.58, .47), dark, .006, 2),
              B('monitor_foot', (.30, -1.70, .0003), (.46, -1.50, .012), dark, .002, 1),
              B('monitor_post', (.36, -1.615, .0122), (.40, -1.585, .1298), dark),
              B('laptop', (-.25, -1.68, .0003), (.02, -1.44, .018), M('laptop_red', (.20, .03, .03), .4), .003, 1)]
    # White cabinets and a door frame by the left wall.
    parts += [B('cabinets', (-2.1, 4.2, g+.0003), (-1.5, 5.8, .25), pale, .004, 1), B('door_post', (-.05, 7.30, g+.0003), (.10, 7.445, h-.0003), dark)]
    return parts


def _chair(name, g):
    """A blue office chair on grey legs, facing -x."""
    blue, steel = K.material('penn_chair', (.10, .24, .50), .8), K.material('penn_steel', (.42, .43, .45), .4, .5)
    soft = K.material('penn_seat', (.03, .035, .05), .9)
    s = g+.44
    parts = [K.box(name+'_seat', (-.23, -.23, s), (.21, .23, s+.05), soft, .02, 2),
             K.move(K.box(name+'_back', (-.018, -.22, 0), (.018, .22, .40), blue, .016, 2), (.255, 0, s+.09), (0, 10, 0))]
    parts += [K.box(name+f'_arm{k}', (.215, y-.012, s-.02), (.240, y+.012, s+.115), steel, .003, 1) for k, y in enumerate((-.12, .12))]
    parts += [K.sweep(name+f'_leg{k}', [(sx*.12, sy*.15, s-.0005), (sx*.26, sy*.24, g+.025)], K.circle(.011, 6), steel,
                      up=(0, 1, 0)) for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))]
    return parts
