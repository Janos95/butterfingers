"""Small game controller, open: yellow rim with its white circuit board, white key frame, clear switches, black top plate (PeerTube, Makoto Workshop, "Pocket SDVX Pico", 611 to 662 s).
In mm: x to the right, y away from the player, z = 0 the top of the board, (0, 0) the middle of the row of four switches.
Places on the board: rays through one frame, fitted to the 2.54 mm grid of the computer module's two rows and the 19.05 mm grid of the keys, 1 pixel (.2 mm) off at most. Switch: the usual MX size (drawing of the maker)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K

box = lambda name, lo, hi, mat, r=0.: K.box(name, np.array(lo)/1e3, np.array(hi)/1e3, mat, r/1e3, 2)
KEYS = dict(a=(-50., 0.), b=(-16.67, 0.), c=(16.67, 0.), d=(50., 0.), l=(-33.34, -37.8), r=(33.34, -37.8))       # where the six switches go
START, KNOBS = (0., 50.6), ((-88., 37.5), (88., 37.5))
BOARD = (-110.6, -60., 110.6, 70.)                       # the opening of the rim
SEAT, WALL, RIM, MAT = 5., 8., 11., -7.                  # height of the frame's floor (on which the switches sit), of its walls (on which the plate lies), of the rim; the mat
POSTS = ((0., 0., 3.85, 4.0), (-5.08, 0., 1.62, 1.75), (5.08, 0., 1.62, 1.75), (-3.81, 2.54, 1.5, 3.), (2.54, 5.08, 1.5, 3.))           # x, y, thickness, its hole


def paint(name, rgb, rough=.45, metal=0., **kw): return K.material('switch_'+name, rgb, rough, metal, **kw)


def round_(name, profile, mat, at=(0, 0), n=24):
    """Revolved about z: (radius, z) from below to above."""
    return K.move(K.revolve(name, [(r/1e3, z/1e3) for r, z in profile], mat, n), (at[0]/1e3, at[1]/1e3, 0), (0, 0, 180/n))


def group(name, parts):
    """Several closed solids as one part, each with its own material."""
    import bmesh, bpy
    bm, mats = bmesh.new(), []
    for ob in parts:
        ob.data.transform(ob.matrix_world)
        a = len(bm.faces)
        bm.from_mesh(ob.data)
        bm.faces.ensure_lookup_table()
        own = list(ob.data.materials)
        for m in own: mats.append(m) if m not in mats else None
        for f in bm.faces[a:]: f.material_index = mats.index(own[f.material_index])
        bpy.data.objects.remove(ob)
    new = K._object(name, bm, mats[0])
    for m in mats[1:]: new.data.materials.append(m)
    return new


def _draw(path, size, back, draw, k=8):
    """A picture of size mm, y up, k pixels per mm; draw(line, poly, dot) in mm."""
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = size
    im = Image.new('RGB', (int((x1-x0)*k), int((y1-y0)*k)),
            back)
    d = ImageDraw.Draw(im)
    q = lambda p: [((x-x0)*k, (y1-y)*k) for x, y in p]
    draw(lambda p, c, w=.2: d.line(q(p), c, max(1, int(w*k)), joint='curve'), lambda p, c: d.polygon(q(p), c), lambda x, y,
         r, c: d.ellipse([(x-r-x0)*k, (y1-y-r)*k, (x+r-x0)*k, (y1-y+r)*k], c))
    im.save(path, quality=93)
    return path


def _board(line, poly, dot):
    g = (90, 92, 95)
    rect = lambda x, y, a, b: line([(x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b), (x-a, y-b)], g, .15)
    for k, (x, y) in KEYS.items():
        rect(x, y, 14.3 if k in 'abcd' else 21.4, 9.5)
    rect(*START, 9.5, 9.5)
    for x, y in KNOBS: [line([(x+13*cos(a), y+13*sin(a)) for a in np.linspace(0, 2*pi, 90)], g, .15)]
    for i in range(20): [dot(-24.1+2.54*i, y, .6, (18, 18, 18)) for y in (20.2, 37.98)]
    for i in range(8): poly([(-15+4.8*i, 27), (-13.8+4.8*i, 27), (-13.8+4.8*i, 31), (-15+4.8*i, 31)], (45, 45, 48))
    for x, y in ((-70, -2), (-71, -20), (-72, -38), (70, -2), (71, -20), (72, -38), (-45, 15), (-14, 16), (14, 16),
                 (45, 16)): poly([(x-1, y-2), (x+1, y-2), (x+1, y+2), (x-1, y+2)], (214, 214, 210))


def _face(line, poly, dot):
    w, g = (232, 232, 230), (124, 116, 66)
    for s in (1, -1):
        m = lambda p: [(s*x, y) for x, y in p]
        for y in (8, -14, -32):
            for i in range(3): poly(m([(108, y+14-3*i), (82+4*i, y-3*i), (82+4*i, y-14+3*i), (84+4*i, y-14+3*i), (84+4*i, y+1-3*i), (108, y+12.6-3*i)]),
                                    g if i else (150, 138, 72))
        for i in range(6): poly(m([(70+5*i, 63), (73+5*i, 63), (77+5*i, 68), (74+5*i, 68)]),
                                w); poly(m([(44+5*i, -58), (47+5*i, -58), (43+5*i, -51), (40+5*i, -51)]), w)
        line(m([(12, 45), (26, 52), (12, 62)]), w, .7)
        line(m([(26, 40), (44, 28), (74, 28)]), g, .9)
        line(m([(20, 58), (48, 58), (60, 44)]), g, .5)
        line(m([(0, 14), (24, 14), (30, 17), (66, 17), (70, 12), (70, -12), (64, -14), (30, -14), (24, -16), (0, -16)]), w,
             .7)
        line(m([(9, -24), (57, -24), (60, -28), (60, -47), (57, -50), (12, -50), (8.5, -46), (8.5, -28), (12, -24)]),
             w, .7)
        for a in range(0, 360, 5): r = 17 if a % 45 else 18.5; line([(s*88+15*cos(radians(a)), 37.5+15*sin(radians(a))),
                (s*88+r*cos(radians(a)), 37.5+r*sin(radians(a)))], w, .5)
        line([(s*88+15*cos(a), 37.5+15*sin(a)) for a in np.linspace(0, 2*pi, 90)], w, .4)
    poly([(0, -20), (4, -24), (0, -28), (-4, -24)], w)


def outline(points): return np.array(points)/1e3


def rect(x, y, a, b): return outline([(x-a, y-b), (x+a, y-b), (x+a, y+b), (x-a, y+b)])


def posts(mat, grow=0.):
    out = []
    for i, (x, y, d, _) in enumerate(POSTS):
        c = .45 if i == 0 else .3
        r = d/2
        m = mat[0] if i < 3 else mat[1]
        out.append(round_('post', [(0, -3.3), (r-c, -3.3), (r, -3.3+c*1.6), (r, .3), (0, .3)], m, (x, y), 24 if i == 0 else 16 if i < 3 else 8))
    return out


def switch(lift=0.):
    """The parts of one switch, z = 0 where it stands on the board."""
    clear, dark, copper, stem = paint('clear', (.74, .75, .76), .22), paint('slot', (.20, .20, .21), .4), paint('copper',
            (.82, .52, .28), .3, .8), paint('stem', (.60, .58, .56), .3)
    low = K.cut(box('low', (-6.93, -6.93, 0), (6.93, 6.93, 5.2), clear, .2), box('slot', (-2.8, -8, -1), (2.8, -3.6, 1.2), dark))
    a, b = rect(0, 0, 7.05, 7.05), rect(0, 0, 6.2, 6.2)
    top = K.loft('top', [np.c_[a, np.full(4, .0059)], np.c_[b, np.full(4, .0116)]], clear)
    parts = [low, box('flange', (-7.8, -7.8, 5), (7.8, 7.8, 6), clear, .2), top,
             box('stem', (-3.3, -2.8, 11.5), (3.3, 2.8, 12.3), stem, .2),
             box('cross', (-2.05, -.65, 12.2), (2.05, .65, 15.2), stem),
             box('cross', (-.65, -2.05, 12.2), (.65, 2.05, 15.2), stem),
             box('window', (-2.6, -6.1, 11.4), (2.6, -4.3, 11.75), dark),
             box('leaf', (-4.6, 4.2, 11.4), (-1.4, 5.4, 11.75), copper),
             box('leaf', (1.2, 4.2, 11.4), (4.2, 5.4, 11.75), copper), *posts((clear, copper))]
    return [K.move(p, (0, 0, lift/1e3)) for p in parts]


@K.model
def switch_switch(): return [group('switch', switch())]


@K.model
def switch_frame():
    """White printed frame, lies loose on the board: six wells with a square hole each; the two lower ones carry the clear guides of a long key.
    Its floor lies .1 under the switches' rims: they stand on the board, as the pins' shoulders do, and do not lie on two things at once."""
    white, guide, wire = paint('frame', (.90, .88, .80), .6), paint('guide', (.76, .77, .77), .22), paint('wire', (.74, .70, .60), .3, .9)
    f = K.extrude('frame', outline([(-66.7, -11.5), (-57.1, -26.3), (-57.1, -49.3), (-9.6, -49.3), (-9.6, -26.3),
                                    (-44., -26.3), (-44., -11.5), (44., -11.5), (44., -26.3), (9.6, -26.3), (9.6, -49.3),
                                    (57.1, -49.3), (57.1, -26.3), (66.7, -11.5), (66.7, 11.5),
                                    (-66.7, 11.5)]), 0, WALL/1e3, white)
    for s in (1, -1): f = K.cut(f, box('low', (min(s*43.9, s*70), -26.35, SEAT-.1), (max(s*43.9, s*70), -11.45, 9), white))
    for k, (x, y) in KEYS.items():
        a = 14.5 if k in 'abcd' else 21.7
        f = K.cut(f, box('well', (x-a, y-9.75, SEAT-.1), (x+a, y+9.75, 9), white))
        f = K.cut(f, box('hole', (x-7, y-7, -1), (x+7, y+7, 6), white))
    parts = [f]
    for x, y in (KEYS['l'], KEYS['r']):
        for s in (1,
                  -1): parts += [box('guide', (min(x+s*9, x+s*17), y-6, SEAT-.3), (max(x+s*9, x+s*17), y+6, 9.), guide, .4),
                  box('post', (min(x+s*11.3, x+s*13.7), y-1.8, 8.9), (max(x+s*11.3, x+s*13.7), y+1.8, 11.), guide, .2),
                  box('clip', (min(x+s*10, x+s*16), y+3.4, 8.9), (max(x+s*10, x+s*16), y+4.4, 9.3), wire)]
    return [group('frame', parts)]


@K.model
def switch_plate():
    """Black top plate, 1.6 thick, with its windows."""
    x0, y0, x1, y1 = BOARD
    black, art = paint('plate', (.03, .03, .032), .3), paint('art', (.8, .8, .8), .3,
            image=_draw(K.TEX/'switch_face.png', BOARD, (9, 9, 10), _face))
    p = K.extrude('plate', K.rounded_rect(((x0+.5)/1e3, (y0+.5)/1e3), ((x1-.5)/1e3, (y1-.5)/1e3), .006, 5), 0, .0016, black)
    for k, (x, y) in KEYS.items(): a = 14.5 if k in 'abcd' else 21.7; p = K.cut(p, box('window', (x-a, y-9.75, -1), (x+a, y+9.75, 3), black))
    x, y = START
    p = K.cut(p, box('window', (x-9.6, y-9.6, -1), (x+9.6, y+9.6, 3), black))
    for at in KNOBS: p = K.cut(p, round_('hole', [(0, -1), (13, -1), (13, 3), (0, 3)], black, at, 40))
    K.paint(p, art, lambda c, n: n[2] > .9)
    K.fit_uv(p, (x0/1e3, y0/1e3), (x1/1e3, y1/1e3))
    return [p]


@K.model
def switch_pad():
    """The controller itself: rim, board with the holes of six switches, first switch in its own small frame, two knobs' shafts, side buttons, lead."""
    x0, y0, x1, y1 = BOARD
    yellow, white, hole = paint('yellow', (.93, .74, .07), .5), paint('under', (.80, .81, .82),
            .35), paint('hole', (.05, .05, .055), .6)
    art = paint('board', (.8, .8, .8), .3,
                image=_draw(K.TEX/'switch_board.png', BOARD, (222, 225, 230), _board))
    metal, black, amber, frame = paint('metal',
                (.62, .62, .64), .3, .9), paint('black', (.04, .04, .042), .4), paint('amber', (.95, .55, .15), .3,
                emit=.6), paint('frame', (.90, .88, .80), .6)
    b = K.extrude('board', rect((x0+x1)/2, (y0+y1)/2, (x1-x0)/2+.5, (y1-y0)/2+.5), -.0016, 0, white)
    for x, y in KEYS.values():
        for i, (u, v, _, d) in enumerate(POSTS): b = K.cut(b,
                round_('hole', [(0, -3), (d/2, -3), (d/2, 1), (0, 1)], hole, (x+u, y+v), 32 if i == 0 else 20 if i < 3 else 12))
    K.paint(b, art, lambda c, n: n[2] > .9)
    K.fit_uv(b, (x0/1e3, y0/1e3), (x1/1e3, y1/1e3))
    rim = K.extrude('rim', K.rounded_rect(((x0-4.2)/1e3, (y0-4.2)/1e3), ((x1+4.2)/1e3, (y1+4.2)/1e3), .010, 6), MAT/1e3, RIM/1e3, yellow)
    rim = K.cut(rim, K.extrude('in', K.rounded_rect((x0/1e3, y0/1e3), (x1/1e3, y1/1e3), .0055, 5), -.02, .02, yellow))
    c = K.loft('lip',
               [np.c_[K.rounded_rect((x0/1e3-a, y0/1e3-a), (x1/1e3+a, y1/1e3+a), .0055+a, 5), np.full(24, z)] for a, z in ((-.0005, .0095), (.0015, .0115))],
               yellow)
    rim = K.cut(rim, c)  # the slanted inner edge
    parts = [b, rim]
    for x in (x0, x1):
        for y in (y0, y1):
            s, t = np.sign(x), 1 if y > 0 else -1
            parts.append(round_('corner',
                    [(0, .02), (5.6, .02), (5.6, WALL), (0, WALL)], yellow, (x-s*4.4, y-t*4.4),
                    24))
            parts.append(round_('insert', [(0, 7), (2, 7), (2, 8.02), (0, 8.02)], metal, (x-s*4.4, y-t*4.4),
                    16))
    x, y = START
    f = K.cut(box('start', (x-11, y-11, .02), (x+11, y+11, WALL), frame, .3),
                            box('well', (x-9, y-9, SEAT), (x+9, y+9, 9), frame))
    parts += [f,
                            *[K.move(p, (x/1e3, y/1e3, .00005)) for p in switch()[:9]]]
    for x, y in KNOBS: parts += [box('knob', (x-6.2, y-6.6, .02), (x+6.2, y+6.6, 6.5), metal, .3),
                                 round_('neck', [(0, 6.4), (3.5, 6.4), (3.5, 12), (0, 12)], metal, (x, y)),
                                 round_('shaft', [(0, 11.9), (3, 11.9), (3, 19.4), (2.6, 20), (0, 20)], black, (x, y))]
    for x, y in KEYS.values(): parts.append(box('light', (x-1.7, y-5.9, .01), (x+1.7, y-4.2, .8), amber if y < -9 else white, .1))
    for x, y in ((-43, 67), (41.5, 67), (-22.5, 67), (-33, -57), (0, -57),
                 (33.5, -57)): parts.append(box('button', (x-3.4, y-2.8, .02), (x+3.4, y+2.8, 3.6), black, .3))
    parts.append(K.sweep('lead',
                         K.smooth(np.array([(1, -15, 1.2), (6, -16, 1.4), (9, -24, 1.3), (6, -36, 1.2), (3, -46, 1.2)])/1e3, 5),
                         K.circle(.0006, 6), black))
    parts.append(box('plug', (.6, -49, .02), (5.4, -45.6, 1.8), frame,
                         .2))
    return parts


@K.model
def switch_mat():
    """Green cutting mat with a 10 mm grid on a dark table."""
    def lines(line, poly, dot):
        for i in range(-30, 31): line([(10*i, -200), (10*i, 200)], (38, 108, 92) if i % 5 else (52, 134, 116), .35)
        for i in range(-20, 21): line([(-300, 10*i), (300, 10*i)], (38, 108, 92) if i % 5 else (52, 134, 116), .35)
    m = paint('mat', (.8, .8, .8), .6,
              image=_draw(K.TEX/'switch_mat.png', (-300, -200, 300, 200), (10, 58, 48), lines, 4))
    edge, wood = paint('mat_edge',
              (.03, .20, .17), .6), paint('table', (.13, .10, .08), .5)
    a = K.extrude('mat', K.rounded_rect((-.3, -.2), (.3, .2), .008, 5), -.003, 0, edge)
    K.paint(a, m, lambda c,
                  n: n[2] > .9)
    K.fit_uv(a, (-.3, -.2), (.3, .2))
    return [a, box('table', (-450, -330, -40), (450, 330, -3.05), wood, 2)]
