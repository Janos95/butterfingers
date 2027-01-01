"""Things: a food processor (HD-EPIC P01-20240204-121042), sizes from single frames against known things (+-5 %)."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K



def _arc(name, r0, r1, z0, z1, a0, a1, mat, step=3., ease=0.):
    """A piece of a ring, angles in degrees, sizes in mm. ease: its ends run out by so much in height (mm) from above and below."""
    n = max(2, round((a1-a0)/step))
    loops = []
    for i in range(n+1):
        a, d = radians(a0+(a1-a0)*i/n), ease if i in (0, n) else 0.
        loops.append([(r*cos(a)/1e3, r*sin(a)/1e3, z/1e3) for r, z in ((r0, z0+d), (r1, z0+d), (r1, z1-d), (r0, z1-d))])
    return K.loft(name, loops, mat)


def rows(a, b, step):
    n = max(1, round(abs(b-a)/step))
    return [a+(b-a)*i/n for i in range(n+1)]


DECK, COLLAR, TIP = 145., 14., 137.                      # mm: top of the motor block, height of the round step on it, tip of the shaft over the deck
LUGS = [35+90*k for k in range(4)]                       # directions of the block's lugs; its knob looks to -90


@K.model
def wide_processor():
    """Motor block: 186 mm wide, deck at 145, on it a round step 112 wide and 14 high with four lugs that stick out 5 mm at its top edge, and the stepped drive shaft. A bowl's lugs go down between them and under them by a turn to the right (clockwise from above)."""
    black, silver, rubber, white = K.material('chess_black', (.028, .028, .032), .16), K.material('chess_silver',
            (.72, .72, .73), .35, .7), K.material('chess_rubber', (.05, .05, .05), .8), K.material('chess_tip',
            (.75, .75, .72), .4)
    ring = lambda a, p, z: [(x, y, z/1e3) for x, y in K.oval(0, 0, a/1e3, a/1e3, a/1e3, p, 72)]
    body = K.loft('block', [ring(*q) for q in ((90, 5, 4), (93, 5, 8), (92.5, 5, 40), (91.5, 4.6, 80),
            (90.5, 3.8, 112), (90, 3., 128), (89, 2.4, 138), (87.5, 2.1, 143), (85, 2., DECK))], black)
    parts = [body, K.revolve('step', K.mm([(0, DECK-1), (56, DECK-1), (56, DECK+5), (56, DECK+COLLAR-.6),
            (55.4, DECK+COLLAR), (30, DECK+COLLAR), (0, DECK+COLLAR)]), black, 120)]
    for k, a in enumerate(LUGS):
        parts.append(_arc(f'lug_{k}', 55.6, 61., DECK+10.5, DECK+COLLAR-.2, a-15, a+15, black, 3., .5))
        parts.append(_arc(f'stop_{k}', 55.6, 61., DECK-.5, DECK+COLLAR-.2, a-19.5, a-16.5, black, 1.5))
    prof = [(12.2, DECK+COLLAR-.5)]+[(12., DECK+z) for z in rows(COLLAR+2, 46, 6)]+[(10.6, DECK+48)]+[(10.4,
             DECK+z) for z in rows(54, 84, 6)]+[(8.2, DECK+87)]+[(8., DECK+z) for z in rows(93, 117, 6)]+[(5.2,
             DECK+121), (5., DECK+128)]
    parts.append(K.revolve('shaft', K.mm([(0, DECK+COLLAR-.5)]+prof+[(0, DECK+128)]), black, 40))
    parts.append(K.revolve('tip', K.mm([(0, DECK+127.8), (3.6, DECK+127.8), (3.6, DECK+TIP-1.5), (2.4, DECK+TIP), (0, DECK+TIP)]), white, 24))
    knob = K.move(K.revolve('knob', K.mm([(0, 0), (22, 0), (22, 13), (20.5, 14.5), (0, 14.5)]), silver, 48), rot=(90, 0, 0))
    bar = K.move(K.box('knob_bar', (-.0035, -.021, .0143), (.0035, .021, .0185), K.material('chess_dark', (.35, .35, .36), .4, .5), .0008, 2),
                 rot=(90, 0, 0))
    parts += [K.move(knob, (0, -.0915, .056)), K.move(bar, (0, -.0915, .056))]
    for k in range(4):
        parts.append(K.move(K.revolve(f'foot_{k}', K.mm([(0, 0), (9, 0), (10, 1), (10, 5), (0, 5)]), rubber, 24),
                            (.066*(1 if k & 1 else -1), .066*(1 if k & 2 else -1), 0)))
    return parts


HIGH, FLOOR, TUBE = 118., 18.5, 80.                      # mm: rim, floor (upper side) and top of the tube over the bowl's lower edge


@K.model
def clear_bowl():
    """Clear bowl with its handle to +x: 177 mm across its rim, 118 high, wall 2.6; in its middle an open tube for the shaft, 36 wide with a hole of 27. Under its floor a ring that goes round the block's step,
    with four lugs inwards, 45 degrees beside the handle and so on. z = 0 is its lower edge, which comes to stand on the deck."""
    clear, thick = K.material('chess_clear', (.93, .955, .97), .06, clear=.94), K.material('chess_clear_thick', (.88, .92, .95), .10, clear=.84)
    w = lambda z: 81.5+5.5*z/114                          # outside of its wall
    out = [(79.4, 0), (81.0, 0)]+[(w(z), z) for z in rows(1, 110, 11)]+[(88.2, 112), (88.6, 113), (88.6, 117.2), (87.8, HIGH)]
    inner = [(85.0, HIGH), (84.4, 117.2), (84.4, 112)]+[(w(z)-2.6, z) for z in rows(104, 24, 11)]+[(76.5, FLOOR+.4),
             (74., FLOOR), (60, FLOOR), (40, FLOOR), (22., FLOOR), (18.6, FLOOR+1)]
    tube = [(18.2-.5*(z-22)/64, z) for z in rows(24, 77.5, 4.5)]+[(17.2, TUBE-.4), (16.6, TUBE), (14.2, TUBE),
            (13.6, TUBE-.4)]+[(13.5, z) for z in rows(77, 22, 7)]+[(13.6, 17), (14.6, 16)]
    under = [(40, 16), (62.6, 16), (62.6, 9), (62.6, 1.5), (63, 1), (65, 1), (65.2, 1.5), (65.2, 16), (79.2, 16), (79.2, 6)]
    parts = [K.revolve('bowl', K.mm(out+inner+tube+under), clear, 96)]
    for k in range(4):
        parts.append(_arc(f'lug_{k}', 57.3, 63., 6., 9.9, 45+90*k-14, 45+90*k+14, clear, 3.5, .4))
    parts.append(K.loft('post', [[((w(z)-1.2)/1e3, -.008, z/1e3), (.100, -.008, z/1e3), (.100, .008, z/1e3),
                                  ((w(z)-1.2)/1e3, .008, z/1e3)] for z in rows(10, 110, 11)], thick))
    path = K.smooth([(.099, 0, .0995), (.120, 0, .1020), (.145, 0, .0995), (.1565, 0, .0850), (.1560, 0, .0590),
                     (.1520, 0, .0330), (.1430, 0, .0190), (.1220, 0, .0165), (.099, 0, .0165)], 4)
    sec = K.rounded_rect((-.010, -.0065), (.010, .0065), .004, 3)
    parts.append(K.sweep('handle', path, sec, thick, up=(0, 1, 0)))
    return parts


@K.model
def wooden_counter(x0=-.75, x1=.75, y0=-.30, step=.20, y1=.75, rise=.06):
    """Oiled wooden worktop, z = 0, and behind y = step a ledge of the same wood that stands `rise` higher, with white tiles along its front; on a closed blue cabinet."""
    from models import textures as T
    wood = K.material('chess_wood', rough=.4, image=T.planks(K.TEX/'planks.jpg'))
    white, blue = K.material('chess_white', (.86, .86, .84), .3), K.material('chess_blue', (.06, .10, .20), .45)
    parts = [K.box_uv(K.box('top', (x0, y0, -.038), (x1, step+.008, 0), wood, .002, 2), .9),
             K.box_uv(K.box('ledge', (x0, step, rise-.030), (x1, y1, rise), wood, .002, 2), .9),
             K.box('core', (x0+.001, step+.010, -.88), (x1-.001, y1-.01, rise-.0302), white), K.box('cabinet',
                   (x0+.02, y0+.03, -.88), (x1-.02, step+.0098, -.0382), blue)]
    n = round((x1-x0)/.15)
    return parts+[K.box(f'tile_{k}', (x0+.15*k+.0015, step+.002, .0004), (x0+.15*(k+1)-.0015, step+.0098, rise-.0304), white, .001, 1) for k in range(n)]


@K.model
def processor_glass(r=.040, foot=.032, height=.100, wall=.0026):
    """Clear cut tumbler with a heavy bottom."""
    glass = K.material('processor_glass', (.93, .95, .95), .04, clear=.985)
    s = lambda z: foot+(r-foot)*z/height
    out = [(0, .001), (foot-.004, .001), (foot-.002, 0), (foot, .002)]+[(s(z), z) for z in (.02, .04, .06, .08, height-.002)]+[(r-.0006, height-.0004)]
    inn = [(r-wall+.0006, height-.0004)]+[(s(z)-wall, z) for z in (height-.002, .08, .06, .04, .022)]+[(foot-wall-.002, .014), (0, .012)]
    return [K.revolve('glass', out+inn, glass, 64)]


@K.model
def cocoa(r=.0375, height=.085):
    """Round pink-red cocoa tin with a black lid."""
    red, black, cream = K.material('cocoa', (.72, .06, .17), .45), K.material('chess_lid', (.04, .04, .045),
                                   .4), K.material('chess_cream', (.88, .80, .72), .5)
    return [K.revolve('tin', [(0, 0), (r-.001, 0), (r, .001), (r, .030), (r, .060), (r, height-.012), (r-.001, height-.0115), (0, height-.0115)], red, 64),
            K.revolve('lid',
                      [(0, height-.0114), (r+.0002, height-.0114), (r+.001, height-.0105), (r+.001, height-.001), (r, height), (0, height)],
                      black, 64)]


@K.model
def mandarin(r=.034):
    """Mandarin with a leaf stalk."""
    peel, green = K.material('chess_peel', (.93, .38, .07), .55), K.material('chess_leaf', (.13, .33, .10), .6)
    pts = [(r*1.06*sin(pi*i/18)**.94 if 0 < i < 18 else 0., r*.92*(1-cos(pi*i/18))) for i in range(19)]
    return [K.revolve('peel', pts, peel, 40), K.revolve('stalk', [(0, r*1.80), (.003, r*1.80), (.0026, r*1.80+.006), (0, r*1.80+.006)], green, 12)]


# mm: the wire's middle, x along the board, y up
HOOKED = tuple((.82*x, .82*y) for x, y in ((0, 18), (0, 30), (0, 52), (-3, 59), (-10, 61), (-16, 63.5), (-18, 70),
                (-19, 80), (-24, 92), (-25, 106), (-18, 121), (-4, 130), (12, 129), (25, 119), (31, 105), (31, 95)))


@K.model
def trouser_hanger(half=115., tall=16.5, thick=5.):
    """Trouser hanger from hifi4_hang_the_empty_hanger__0334_732: a red-brown lacquered board 230 x 33 x 10 (33: the glove's jaws held it at 30 to 32), a blue-green clip on each end, a hook of 3.6 mm wire that stands on the middle of its upper edge
    with a jog and opens to the side. x along the board, y up when it hangs, z through it; origin in the middle of the board."""
    wood, steel, teal = K.material('chess_red_wood', (.32, .095, .05), .30), K.material('chess_wire', (.70, .71, .72),
                                   .22, .9), K.material('chess_teal', (.02, .37, .43), .30, .2)
    h, t, r = tall/1e3, thick/1e3, .0025
    ring = []
    for z0, y0, y1 in ((t, -h+r, h-r), (-t, h-r, -h+r)):
        ring += [(y0+(y1-y0)*k/6, z0) for k in range(7)]
        s = 1 if y1 > 0 else -1
        ring += [(s*(h-r*.3), z0-(r*.3)*(1 if z0 > 0 else -1)), (s*h, z0-r*(1 if z0 > 0 else -1)),
                 (s*h, 0.)]+[(s*h, -z0+r*(1 if z0 > 0 else -1)), (s*(h-r*.3), -z0+(r*.3)*(1 if z0 > 0 else -1))]
    board = K.loft('board', [[(x/1e3, y, z) for y, z in ring] for x in rows(-half, half, 6)], wood)
    K.box_uv(board, .5)
    hook = K.sweep('hook', [(p.x/1e3, p.y/1e3, 0) for p in K.smooth([(x, y, 0) for x, y in HOOKED], 3)], K.circle(.0018, 10), steel, (0, 0, 1))
    end = HOOKED[-1]
    ball = K.move(K.revolve('tip', [(0, -.0025), *[(.0025*cos(radians(a)), .0025*sin(radians(a))) for a in (-60, -30, 0, 30, 60)], (0, .0025)], steel, 12),
                  (end[0]/1e3, end[1]/1e3, 0))
    parts = [board, K.join(hook, ball)]
    for s in (-1, 1):
        a, b = sorted((s*(half+4), s*(half+24)))
        parts.append(K.box(f'clip_{s}', (a/1e3, -.024, -.0085), (b/1e3, .024, .0085), teal, .003, 2))
        a, b = sorted((s*(half-3), s*(half+6)))
        parts += [K.box(f'rod_{s}_{i}', (a/1e3, y-.0016, -.0016), (b/1e3, y+.0016, .0016), steel, .0006, 1) for i, y in enumerate((-.010, .010))]
    return parts


@K.model
def hanger_table(x=1.05, y=.75, high=.75):
    """Pale birch table top 25 mm thick on four white legs; its top at z = 0, origin in the middle."""
    from models import textures as T
    wood, white = K.material('chess_birch', (.80, .66, .45), .4), K.material('chess_leg', (.88, .88, .87), .4)
    parts = [K.box('top', (-x/2, -y/2, -.025), (x/2, y/2, 0), wood, .003, 2)]
    return parts+[K.box(f'leg_{i}', (a*(x/2-.06)-.02, b*(y/2-.06)-.02, -high), (a*(x/2-.06)+.02, b*(y/2-.06)+.02, -.0252), white, .002, 1) for i,
                  (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]


@K.model
def dark_lamp():
    """Table lamp: a dark foot and stem, a white cloth shade."""
    dark, shade = K.material('chess_foot', (.05, .045, .045), .35), K.material('chess_shade', (.90, .89, .86), .8)
    return [K.revolve('foot',
                      [(0, 0), (.058, 0), (.060, .003), (.060, .016), (.030, .030), (.016, .060), (.012, .150), (.012, .225), (0, .225)],
                      dark, 48),
            K.revolve('shade', [(0, .2255), (.128, .2255), (.130, .228), (.100, .398), (.098, .400), (0, .400)], shade, 64)]


SQUARE, PLATE = .031, .018                               # chess board: pitch of the squares, height of its upper face over the table


def _man(kind):
    """Outline (r, z) in mm of a small turned plastic chess piece, from its foot up. Pawn measured (foot 17 across, 24.5 high, +-1); the others: feet measured, heights guessed."""
    ball = lambda r, z, neck: [(r*cos(a), z+r*sin(a)) for a in np.linspace(-np.arccos(neck/r), radians(75), 7)]
    if kind == 'pawn':
        return [(0, 0), (8., 0), (8.5, .6), (8.5, 2.6), (7.2, 3.6), (7., 5.2), (5.4, 6.4), (4.2, 9.5), (3.5, 14.2),
                (4.9, 14.9), (4.9, 15.8), (3.3, 16.6)]+ball(4.2, 20.3, 3.3)+[(0, 24.5)]
    if kind == 'rook':
        return [(0, 0), (8.7, 0), (9.2, .7), (9.2, 3.2), (7.8, 4.4), (7.4, 6.4), (5.6, 8.4), (4.9, 14), (4.8, 20),
                (6.6, 21.5), (6.8, 28), (4.8, 28), (4.8, 26), (0, 26)]
    if kind == 'bishop':
        return [(0, 0), (8.7, 0), (9.2, .7), (9.2, 3.2), (7.8, 4.4), (7.4, 6.4), (5.4, 8.6), (3.9, 15), (3.5, 21),
                (5.6, 22), (5.6, 23), (3.8, 24), (4.9, 28), (4.4, 31.5), (2., 35), (1.6, 36.4), (0, 37)]
    if kind == 'royal':
        return [(0, 0), (9.2, 0), (9.8, .7), (9.8, 3.4), (8.2, 4.8), (7.8, 7), (5.6, 9.6), (4.1, 18), (3.8, 27),
                (6., 28), (6., 29.2), (4.2, 30.2), (5.8, 38), (4.6, 39), (0, 40.5)]
    return [(0, 0), (8.7, 0), (9.2, .7), (9.2, 3.2), (7.8, 4.4), (7.4, 6.4), (6.2, 8.), (0, 8.)]             # what the knight's head stands on


def man(kind, mat, n=24, name='man'):
    ob = K.revolve(name, K.mm(_man(kind)), mat, n)
    if kind == 'knight':
        side = [(-5.6, 7.6), (5.2, 7.6), (4.6, 13), (3.4, 17), (6.2, 18.2), (8.6, 17.6), (9.2, 20.4), (5.2, 25.4),
                (1.6, 28.6), (.4, 31), (-1.2, 28.8), (-4.2, 26), (-5.8, 20), (-5.6, 13)]
        ob = K.join(ob, K.extrude(name+'_head', [(x/1e3, z/1e3) for x, z in side], -.0032, .0032, mat, .001, 1, axes='xzy'))
    return ob


@K.model
def chess_piece(kind='pawn'):
    """White plastic chess piece of a folding travel set (ABC-130k train episode 47683). Its foot is flat, z up."""
    return [man(kind, K.material('chess_ivory', (.80, .74, .62), .35))]


@K.model
def starting_chess_board(theirs=True):
    """The folding board of that set: 8 x 8 squares of 31 mm (fitted in four wrist frames with the arm's own joints: 30.4 to 31.3), a white line and a black rim, a seam across its middle; ranks along x, x = -4 squares is White's edge.
    With the sixteen black pieces of the far side on it, which are part of it. Middle of its underside at 0."""
    from PIL import Image, ImageDraw
    n, side = 1024, 8*SQUARE+.030
    k = n/side
    a = .015*k
    im = Image.new('RGB', (n, n), (20, 21, 22))
    d = ImageDraw.Draw(im)
    d.rectangle([a-.0016*k, a-.0016*k, n-a+.0016*k, n-a+.0016*k], fill=(214, 216, 220))
    for i in range(8):
        for j in range(8): d.rectangle([a+i*SQUARE*k, a+j*SQUARE*k, a+(i+1)*SQUARE*k, a+(j+1)*SQUARE*k],
                                       fill=(150, 155, 168) if (i+j) % 2 else (22, 24, 25))
    d.line([n/2, 0, n/2, n], fill=(8, 8, 8), width=2)
    im.save(K.TEX/'chess_chess.png')
    top, black = K.material('chess_chess_top', rough=.35, image=K.TEX/'chess_chess.png'), K.material('chess_chess_rim', (.018, .019, .020), .4)
    h = side/2
    line = lambda q, z: [(-q, -q, z), (q, -q, z), (q, q, z), (-q, q, z)]
    body = K.loft('board', [line(h+.002, 0), line(h+.004, .002), line(h+.004, PLATE-.002), line(h+.002, PLATE-.0002), line(h, PLATE)], black)
    K.paint(body, top, lambda c, m: c.z > PLATE-.0001 and m.z > .9)
    lay = body.data.uv_layers.active or body.data.uv_layers.new(name='UVMap')
    for f in body.data.polygons:
        if f.normal.z > .9 and f.center.z > PLATE-.0001:
            for l in f.loop_indices:
                v = body.data.vertices[body.data.loops[l].vertex_index].co
                lay.data[l].uv = (v.x/side+.5, v.y/side+.5)
    parts = [body]
    if theirs:
        ebony = K.material('chess_ebony', (.016, .016, .017), .35)
        for j, kind in enumerate(('rook', 'knight', 'bishop', 'royal', 'royal', 'bishop', 'knight', 'rook')):
            for i, what in ((3.5, kind), (2.5, 'pawn')):
                parts.append(K.move(man(what, ebony, 20, f'black_{int(2*i)}_{j}'), (i*SQUARE, (j-3.5)*SQUARE, PLATE+.0001), (0, 0, 180)))
    return parts


@K.model
def chess_mat(x=1.1, y=.8, high=.76):
    """Work table with a dark rubber mat; its top at z = 0, origin in the middle."""
    mat, leg = K.material('chess_rubber', (.045, .05, .05), .8), K.material('chess_alloy', (.62, .63, .64), .35, .8)
    return [K.box('top', (-x/2, -y/2, -.03), (x/2, y/2, 0), mat, .003, 2)]+[K.box(f'leg_{i}',
                  (a*(x/2-.05)-.02, b*(y/2-.05)-.02, -high), (a*(x/2-.05)+.02, b*(y/2-.05)+.02, -.0302), leg, .002,
                  1) for i, (a, b) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1)))]



# ---- The oven, EPIC-KITCHENS-100 P06_05, 1009-1025 s. z = 0 is the cavity's floor, y = 0 its mouth. mm. The shelf's width against the hand and the door's 595; the rest from built-in ovens of 60 cm.
LEVEL, PITCH, RAIL, PAIR = 60., 45., 202., 17.           # axis of the lowest rail; from level to level; the rails' axes in x; from the lower to the upper wire of a pair


def _rod(name, pts, r, mat, n=8, up=(0, 0, 1)):
    return K.sweep(name, [(x/1e3, y/1e3, z/1e3) for x, y, z in pts], K.circle(r/1e3, n), mat, up)


def _shelf(name, mat, z=0., y0=0.):
    """Wire shelf 416 x 351: a frame of 6 mm wire, nine thinner wires on it from front to back, a raised stop along its back. y = 0 is the axis of its front bar."""
    r = 14.
    turn = lambda cx, cy, a0: [(cx+r*cos(radians(a0+18*k)), cy+r*sin(radians(a0+18*k)), 0) for k in range(6)]
    ring = turn(205-r, r, -90)+turn(205-r, 345-r, 0)+turn(-205+r, 345-r, 90)+turn(-205+r, r, 180)
    bm = [(x, y+y0, z) for x, y, _ in ring]
    n = len(bm)
    loops = []
    for i in range(n):                                   # a closed ring: sections stand across the wire's direction
        a, b = np.array(bm[i-1]), np.array(bm[(i+1) % n])
        t = (b-a)/np.linalg.norm(b-a)
        u = np.array([0, 0, 1.])
        v = np.cross(t, u)
        c = np.array(bm[i])
        loops.append([tuple((c+3*(cos(q)*v+sin(q)*u))/1e3) for q in np.linspace(0, 2*pi, 10, endpoint=False)])
    import bmesh
    b = bmesh.new()
    rings = [[b.verts.new(p) for p in l] for l in loops]
    for i in range(n):
        for k in range(10): b.faces.new((rings[i][k], rings[i][(k+1) % 10], rings[(i+1) % n][(k+1) % 10], rings[(i+1) % n][k]))
    parts = [K._object(name+'_frame', b, mat)]
    for i in range(9):
        x = -168+42*i
        parts.append(_rod(f'{name}_wire_{i}', [(x, y0-1.5, z+3.9), (x, y0+172, z+3.9), (x, y0+346.5, z+3.9)], 1.7, mat))
    parts.append(_rod(name+'_stop', [(x, y0+345-6*(1-abs(k)), z+4+18*k) for x,
                                     k in ((-189, 0), (-189, .5), (-187, .85), (-180, 1))]+[(0, y0+345, z+22)]+[(x, y0+345-6*(1-abs(k)), z+4+18*k) for x,
                                     k in ((180, 1), (187, .85), (189, .5), (189, 0))], 2.5, mat, up=(0, 1, 0)))
    return parts


@K.model
def oven_shelf():
    """The loose wire shelf. x across, y back, origin in the axis of the front bar's middle."""
    return _shelf('shelf', K.material('chess_chrome', (.80, .81, .82), .18, 1.))


@K.model
def shelf_oven():
    """Built-in oven under a worktop: cavity 444 x 400 x 330, on both side walls five pairs of chrome wires, a second shelf fixed in the uppermost pair, a glass door on a hinge below with a bar handle."""
    from models import textures as T
    b = lambda n, lo, hi, m, r=.0: K.box(n, [v/1e3 for v in lo], [v/1e3 for v in hi], m, r, 2)
    enamel, black, glass = K.material('chess_enamel', (.17, .175, .18), .25), K.material('chess_oven_black',
                                      (.022, .022, .024), .2), K.material('chess_oven_glass', (.035, .04, .042), .06)
    chrome, stone, white = K.material('chess_chrome', (.80, .81, .82), .18, 1.), K.material('chess_worktop',
                                      (.62, .60, .56), .3), K.material('chess_front_white', (.80, .82, .84), .4)
    steel, lamp = K.material('chess_handle', (.70, .71, .72), .3, .9), K.material('dark_lamp', (1., .93, .80), .5, emit=3.)
    parts = [b('floor', (-297, 0, -45), (297, 430, 0), enamel), b('ceiling', (-297, 0, 330), (297, 430, 372), enamel),
             b('left', (-297, 0, .1), (-222, 430, 329.9), enamel),
             b('right', (222, 0, .1), (297, 430, 329.9), enamel),
             b('back', (-221.9, 400, .1), (221.9, 430, 329.9), enamel), b('light', (150, 393, 285), (195, 399.9, 318),
               lamp), b('panel', (-297, -20, 372.1), (297, 430, 462), black, .002),
             b('worktop', (-620, -45, 462.1), (900, 560, 500), stone, .003), b('cupboard_l', (-620, -18, -400),
               (-300, 540, 462), white, .002), b('cupboard_r', (300, -18, -400), (900, 540, 462), white, .002),
             b('below', (-297, -10, -400), (297, 430, -75), white, .002), b('wall', (-620, 560.1, -400), (900, 575, 1100), white)]
    for i, x in enumerate((-180, -60, 60, 180)):
        parts.append(K.move(K.revolve(f'knob_{i}', K.mm([(0, -1), (17, -1), (17, 12), (14, 17), (0, 17)]), steel, 28), (x/1e3, -.020, .417), (90, 0, 0)))
    for s in (-1, 1):
        for y in (22, 110, 200, 290, 378):
            parts.append(_rod(f'post_{s}_{y}', [(s*216.3, y, 34), (s*216.3, y, 288)], 2.5, chrome, up=(1, 0, 0)))
        for k in range(5):
            for j in range(2):
                z = LEVEL+PITCH*k+PAIR*j
                parts.append(_rod(f'rail_{s}_{k}_{j}', [(s*216.3, 14, z), (s*209, 14, z), (s*(RAIL+1), 17, z),
                        (s*RAIL, 24, z), (s*RAIL, 200, z), (s*RAIL, 378, z), (s*(RAIL+1), 385, z), (s*209, 388, z),
                        (s*216.3, 388, z)], 2.5, chrome))
    parts += _shelf('upper', chrome, LEVEL+PITCH*4+5.6, 40)
    door = b('door', (-280, -37, -44), (280, -2, 340), black, .003)
    K.join(door, b('pane', (-215, -3, 0), (215, -1.2, 290), glass))
    K.join(door, _rod('handle', [(-215, -80, 300), (0, -80, 300), (215, -80, 300)], 8, steel, 16))
    for s in (-1, 1): K.join(door, _rod('stay', [(s*190, -80, 300), (s*190, -30, 300)], 6, steel, 12))
    K.move(door, (0, .0195, .042))
    door.location = (0, -.0195, -.042)      # drawn about its hinge
    return parts+[door], {'door': dict(joint='hinge', origin=[0., -.0195, -.042], axis=[1., 0., 0.], limits=[0., 1.5708], q0=0.)}


# ---- The power supply, diode.zone "repairing worn out encoder knob on HP/Agilent E36xx power supplies", 632-764 s. mm. Panel frame: x right, y up, z out of the front, 0 on its face. Outside 213 x 133 (maker);
# the rest by eye from the film against it.
PSU = dict(w=106.5, h=66.5, deep=36., wall=2.5, plate=3., seat=-18., pcb=1.6, shaft=(72., 41.),
           posts=(38., 56., 74., 92.), post_y=-44., frame=26., latch=30.)
PSU_BOARD = (-94., -14., 94., 60.)                       # its edges
PSU_HOOKS = [('a', -50., 1), ('b', 45., 1), ('c', -50., -1), ('d', 45., -1)]


def _bx(n, lo, hi, m, r=.0, s=2): return K.box(n, [v/1e3 for v in lo], [v/1e3 for v in hi], m, r/1e3, s)


def _cyl(n, x, y, r, z0, z1, m, k=32): return K.move(K.revolve(n, K.mm([(0, z0), (r, z0), (r, z1), (0, z1)]), m, k), (x/1e3, y/1e3, 0))


@K.model
def psu_panel():
    """Front panel of a bench power supply: 213 x 133 x 36, open behind. In it seats for the circuit board, two bending hooks along its top wall and two free ones below; a hole for the turning shaft, four for the binding posts, an opening in
    each side wall for the housing's catches. The keys and the dark window strip are in it already."""
    p = PSU
    w, h, d, t = p['w'], p['h'], p['deep'], p['wall']
    grey, dark, key, ink = K.material('chess_psu_grey', (.80, .79, .75), .5), K.material('chess_psu_strip',
                                      (.03, .03, .035), .15), K.material('chess_psu_key', (.70, .70, .68),
                                      .45), K.material('chess_psu_ink', (.25, .25, .27), .6)
    shell = _bx('shell', (-w, -h, -d), (w, h, 0), grey, 2., 3)
    K.cut(shell, _bx('c', (-w+t, -h+t, -d-5), (w-t, h-t, -p['plate']), grey))
    sx, sy = p['shaft']
    K.cut(shell, _cyl('c', sx, sy, 5., -10, 5, grey, 40))
    K.cut(shell, _bx('c', (-81, 30, -10), (29, 52, 5), grey))
    for x in p['posts']: K.cut(shell, _cyl('c', x, p['post_y'], 8., -10, 5, grey, 40))
    for s in (-1, 1): K.cut(shell, _bx('c', (min(s*100, s*120), 22, -34), (max(s*100, s*120), 34, -27), grey))
    strip = _bx('strip', (-101, 21, .02), (101, 60, .8), dark)
    K.cut(strip, _cyl('c', sx, sy, 7.5, -5, 5, dark, 40))
    parts = [shell, strip]
    for i, (x, y) in enumerate([(-78, 6), (-62, 6), (-38, 8), (-22, 8), (-6, 8), (10, 8), (-38, -6), (-22, -6),
                                (-6, -6), (10, -6), (52, 6), (68, 6), (84, 6), (68, -8), (-70, -8)]):
        parts += [_bx(f'key_{i}', (x-5.5, y-3.5, .02), (x+5.5, y+3.5, 3.), key, .6, 1)]
    parts += [_bx('label', (-8, -56, .02), (18, -44, .1), ink), _cyl('power', -84, -46, 5., .02, 4., key)]
    for i, (x, y) in enumerate([(-88, 55), (-88, -9), (88, 55), (88, -9), (-2, 57),
                                (26, -10)]): parts.append(_cyl(f'seat_{i}', x, y, 2.5, p['seat'], -3.02, grey, 16))
    joints = {}
    for n, x, s in PSU_HOOKS:                            # each a strip 1.6 thick that turns about its foot; its nose lies 1.2 over the board's edge
        edge = PSU_BOARD[3 if s > 0 else 1]
        z0 = -5.
        q = [(1.0, 0), (2.6, 0), (2.6, -19.2), (2.0, -19.2), (-1.2, -15.8), (-1.2, -14.8), (1.0, -14.8)]
        q = [(s*u, z) for u, z in q]
        q = q if s < 0 else q[::-1]
        a = K.extrude('hook_'+n, [(u/1e3, z/1e3) for u, z in q], -.0045, .0045, grey, axes='yzx')
        a.location = (x/1e3, edge/1e3, z0/1e3)
        parts.append(a)
        joints['hook_'+n] = dict(joint='hinge', axis=[float(s), 0., 0.], limits=[-.02, .25], q0=0.,
                stiffness=1.3, rest=0., damping=.004, friction=0., mu=.25, mass=.006)
    return parts, joints


@K.model
def psu_board():
    """The panel's circuit board, in the panel's frame: 188 x 74 x 1.6, on its front side the display block, the switches and the encoder with its flatted shaft of 6 mm."""
    p = PSU
    green, black, steel, glass, tin = K.material('chess_pcb', (.05, .36, .12),
            .35), K.material('chess_pcb_black', (.05, .05, .055), .5), K.material('chess_steel', (.70, .70, .70), .3,
            .9), K.material('chess_vfd', (.10, .12, .12), .1), K.material('chess_tin', (.70, .72, .70), .4, .6)
    x0, y0, x1, y1 = PSU_BOARD
    z = p['seat']
    sx, sy = p['shaft']
    out = K.subdivide([(x0/1e3, y0/1e3), (x1/1e3, y0/1e3), (x1/1e3, y1/1e3), (x0/1e3, y1/1e3)], .005)
    parts = [K.extrude('pcb', out, (z-p['pcb'])/1e3, z/1e3, green),
             _bx('display', (-80, 31, z+.02), (28, 51, -3.6), glass, .6, 2),
             _bx('encoder', (sx-6.5, sy-6.5, z+.02), (sx+6.5, sy+6.5, -9), black, .4, 1)]
    parts.append(K.move(K.revolve('bushing', K.mm([(0, -9.02), (4.5, -9.02), (4.5, 1.8), (4., 2.4), (0, 2.4)]), steel, 40), (sx/1e3, sy/1e3, 0)))
    flat = lambda r, f: [(sx+x, sy+y) for x, y in [(r*cos(radians(a)),
            r*sin(radians(a))) for a in np.linspace(90+np.degrees(np.arccos(f/r)), 450-np.degrees(np.arccos(f/r)),
            28)]]
    loops = [[(x/1e3, y/1e3, zz/1e3) for x, y in flat(r, f)] for zz, r,
             f in ((2.42, 3., 1.5), (5, 3., 1.5), (8, 3., 1.5), (11, 3., 1.5), (13.2, 3., 1.5), (14., 2.3, 1.1))]
    parts.append(K.loft('shaft', loops, steel))
    for i, (x, y) in enumerate([(-78, 6), (-62, 6), (-38, 8), (-22, 8), (-6, 8), (10, 8), (-38, -6), (-22, -6),
                                (-6, -6), (10, -6), (52, 6), (68, 6), (84, 6), (68, -8),
                                (-70, -8)]): parts.append(_bx(f'switch_{i}', (x-3, y-3, z+.02), (x+3, y+3, z+4),
                                black))
    rng = np.random.default_rng(3)
    for i in range(14): x, y = rng.uniform(-86, 86), rng.uniform(-6,
            52); parts.append(_bx(f'pad_{i}', (x-1.2, y-.8, z-p['pcb']-.35), (x+rng.uniform(1.2, 5), y+.8, z-p['pcb']-.02), tin))
    return parts


@K.model
def psu_knob():
    """Knob 25 mm wide with a D-shaped hole 6.3 wide behind; its back lies in z = 0, its front at 17."""
    grey, dark = K.material('chess_psu_key', (.70, .70, .68), .45), K.material('chess_psu_ink', (.25, .25, .27), .6)
    ring = lambda r, z, n=48: [(r*cos(2*pi*k/n)/1e3, r*sin(2*pi*k/n)/1e3, z/1e3) for k in range(n)]
    body = K.loft('body', [ring(*q) for q in ((12.2, 0), (12.7, .6), (12.6, 4), (12.5, 8), (12.4, 12), (12.2, 15.5), (11.4, 17))], grey)
    K.cut(body, _cyl('c', 0, 0, 6., -5, 4, grey, 40))
    r, f = 3.15, 1.65
    a0 = np.degrees(np.arccos(f/r))
    d = [(r*cos(radians(a))/1e3, r*sin(radians(a))/1e3) for a in np.linspace(90+a0, 450-a0, 28)]
    K.cut(body, K.extrude('c', d, .003, .0148, grey))
    return [body, K.move(_bx('mark', (-1, 6, 17.02), (1, 10.5, 17.3), dark), (0, 0, 0))]


@K.model
def psu_housing():
    """The housing, fixed, seen from the front (-y): behind the panel's place a frame that goes into the panel, two springy catches at its sides, four binding posts. Origin: the middle of the panel's face when it is on."""
    p = PSU
    w, h, f = p['w'], p['h'], p['frame']
    case, sheet, dark, red, steel = K.material('chess_psu_case', (.62, .60, .55), .45), K.material('chess_psu_sheet',
            (.62, .63, .63), .35, .8), K.material('chess_pcb_black', (.05, .05, .055),
            .5), K.material('chess_post_red', (.62, .05, .06), .35), K.material('chess_steel', (.70, .70, .70), .3,
            .9)
    parts = [_bx('case', (-w, 36.5, -h-.8), (w, 236, h), case, 1.5, 2),
             _bx('frame', (-101.5, f, -62.5), (101.5, 36.45, 62.5), sheet, 1.5, 2),
             _bx('hole', (-90, f-.05, -20), (30, f-.01, 50), dark),
             _bx('strap', (-w+8, 40, h+.02), (w-8, 44, h+1), case)]
    for i, x in enumerate(p['posts']):
        c = red if i in (0, 2) else dark
        k = lambda n, prof, m: K.move(K.revolve(n, K.mm(prof), m, 32), (x/1e3, 0, p['post_y']/1e3), (90, 0, 0))      # its axis along -y
        parts += [k(f'post_{i}', [(0, -f+.02), (6.4, -f+.02), (6.4, 10), (6.4, 26), (5.4, 27.4), (0, 27.4)], c),
                  k(f'tip_{i}', [(0, 27.42), (4., 27.42), (3.4, 32), (0, 32)], steel)]
    joints = {}
    for n, s in (('catch_l', -1), ('catch_r', 1)):       # turns about its rear end, 32 behind the nose
        q = [(98., 32), (98., -4), (102., -4), (106., .4), (106., 1.6), (101.4, 1.6), (101.4, 32)]
        q = [(s*u-s*99., v-32) for u, v in q]
        q = q if s < 0 else q[::-1]
        a = K.extrude(n, [(u/1e3, v/1e3) for u, v in q], -.0045, .0045, steel)
        a.location = (s*.099, (32+32)/1e3, .028)
        parts.append(a)
        joints[n] = dict(joint='hinge', axis=[0., 0., -float(s)], limits=[-.02, .25], q0=0.,
                                          stiffness=4., rest=0., damping=.01, friction=0., mu=.25, mass=.012)
    return parts, joints


@K.model
def psu_stand():
    """Two blocks of wood on a board, 97 high, on which the panel lies face down; the blocks touch it only at its left and right margin. Origin under its middle."""
    wood, base = K.material('chess_block', (.62, .47, .30), .6), K.material('chess_block_base', (.45, .33, .20), .6)
    return [_bx('base', (-108, -40, 0), (108, 40, 10), base, 1.)]+[_bx(f'block_{s}', (min(s*92.5, s*108), -58, 10.02),
                (max(s*92.5, s*108), 58, 97), wood, 1.) for s in (-1, 1)]


# ---- The Mobilefuge, a printed hand centrifuge. Its makers' own drawings (jar, lid, rotor; CC BY 4.0, zenodo 7032655), film zenodo 7011493. mm; z = 0 is the table under the closed bottom.
FUGE = dict(low=39., rim=96.5, inner=45., core=46.25, wall=47.5, hub=56.1, shaft=8., lead=21.6)      # jar's own zero, its rim, radii, top of the motor (from the film), free shaft (from the film)
SLOT = (41., -2., 50.)                                   # rotor: a point on the slanted hole's axis (out, up) and its angle from upright


def _worm(name, r, bulge, wide, z0, z1, start, mat, hand=1., foot=.8, per=80):
    """One ridge of the makers' thread, right-handed: a flat round arch `bulge` high and 2 x `wide` broad at its foot, on the wall r (bulge < 0: inwards), cut off level at z0 and z1."""
    lead = FUGE['lead']
    n = round((z1-z0+2*wide-.4)/lead*per)
    loops = []
    for i in range(n+1):
        c = z0-wide+.2+(z1-z0+2*wide-.4)*i/n
        a = start+2*pi*(c-z0)/lead
        lo, hi = max(-1., (z0-c)/wide), min(1., (z1-c)/wide)
        pts = [(r+bulge*(1-u*u)+(1e-3 if bulge > 0 else -1e-3), c+wide*u) for u in (lo+(hi-lo)*k/6 for k in range(7))]
        back = r-foot if bulge > 0 else r+foot
        sec = [(back, c+wide*lo)]+pts+[(back, c+wide*hi)]
        loops.append([(q*cos(a)/1e3, q*sin(a)/1e3, z/1e3) for q, z in sec])
    return K.loft(name, loops, mat)


@K.model
def centrifuge_jar():
    """Blue jar with its black bottom screwed on: 95 wide, rim at 96.5, inside 90; a window for the cable's plug; in it the motor in its printed springs, a thin shaft of 2 mm that stands 8 mm out of it. Outside at the rim two coarse ridges of thread, 21.6 mm a turn."""
    from models import centrifuge_lab as finish
    p = FUGE
    blue = finish.filament(blue=True)
    black = K.material('chess_socket', (.068, .062, .073), .41)
    white = finish.motor()
    steel = K.material('chess_spindle', (.82, .79, .71), .22, .83)
    z0, h, i, c, w = p['low'], p['rim'], p['inner'], p['core'], p['wall']
    jar = K.revolve('jar', K.mm([(i, 20)]+[(w, 20)]+[(w, z) for z in rows(30, 72, 7)]+[(w, z0+38.5),
            (c, z0+39.75)]+[(c, z) for z in rows(84, h-.4, 4)]+[(c-.4, h),
            (i+.3, h)]+[(i, z) for z in rows(h-.4, 20.5, -7)]), blue, 120)
    K.cut(jar, _bx('c', (-10, -60, 21), (10, -30, 57), blue))
    parts = [jar, K.revolve('floor', K.mm([(8.5, z0), (i-.01, z0), (i-.01, z0+2.5), (8.5, z0+2.5)]), blue, 96),
             _bx('plug', (-8, -46, 26), (8, -20, 38), black, 1.)]
    parts.append(K.revolve('hub', K.mm([(8.02, z0+2.6), (8.7, z0+2.6), (8.7, z0+20), (8.02, z0+20)]), blue, 48))
    parts.append(K.revolve('ring', K.mm([(19.4, z0+2.6), (20., z0+2.6), (20., z0+20), (19.4, z0+20)]), blue, 72))
    # Thirds retain the old 22.5 degree corners, including each spring's two
    # flat ends. Maximum rise above an old chord is 5.3*(cos(pi/48)-cos(pi/16)).
    arc = np.linspace(0, pi, 25)
    for k in range(8):
        a = 2*pi*k/8
        m = (8.7+19.4)/2
        pts = [(m*cos(a)+r*cos(a+t), m*sin(a)+r*sin(a+t))
               for r, angles in ((5.3, arc[::-1]), (5.3-.6, arc)) for t in angles]
        parts.append(K.extrude(f'spring_{k}', [(x/1e3, y/1e3) for x, y in pts][::-1], (z0+2.6)/1e3, (z0+20)/1e3, blue))
    parts += [K.revolve('motor', K.mm([(0, z0-10), (8., z0-10), (8., p['hub']-1), (7., p['hub']), (0, p['hub'])]), white, 48),
              K.revolve('shaft', K.mm([(0, p['hub']-.5), (1., p['hub']-.5), (1., p['hub']+2), (1., p['hub']+4),
                                       (1., p['hub']+6), (1., p['hub']+p['shaft']-.3), (.7, p['hub']+p['shaft']),
                                       (0, p['hub']+p['shaft'])]), steel, 32)]
    for k in range(2): parts.append(_worm(f'thread_{k}', c, 1.25, 1.56, z0+41.25, z0+56.25, k*pi, blue))
    for part in parts:
        if part.name == 'motor':
            K.fit_uv(part, (-.008, -.008), (.008, .008))
        elif part.name == 'floor':
            finish.deck(part)
        elif part.name not in ('shaft', 'plug'):
            finish.layers(part)
    parts.append(_fuge_cup('bottom', 0., 1., finish.knurl()))
    return parts


def _fuge_cup(name, z, up, mat, ribs=96):
    """A lid's cup 20 high with its plate at z, open upwards (up = 1) or downwards (-1); outside ribs in place of the crossed knurl."""
    ring = lambda r, q, d=0.: [((r-(d if k & 1 else 0))*cos(pi*k/ribs)/1e3,
                                (r-(d if k & 1 else 0))*sin(pi*k/ribs)/1e3, (z+up*q)/1e3) for k in range(2*ribs)]
    loops = [ring(50.6, 0), ring(51.9, .8, .6), ring(51.9, 7, .6), ring(51.9, 13, .6), ring(51.9, 19.4, .6),
             ring(51., 20), ring(48.7, 20), ring(48.125, 19.4), ring(48.125, 13), ring(48.125, 7), ring(48.125, 2.5)]
    from models.centrifuge_lab import cup_finish
    return cup_finish(K.loft(name, loops if up > 0 else [l[::-1] for l in loops], mat))


@K.model
def centrifuge_lid():
    """The black lid, 104 wide and 20 high, open below; inside two ridges that run under those of the jar. z = 0 is its lower edge; closed, its plate (17.5) lies on the jar's rim."""
    from models.centrifuge_lab import knurl
    black = knurl()
    return [_fuge_cup('cup', 20., -1., black)]+[_worm(f'thread_{k}', 48.125, -1.25, 1.8, 2.5, 17.45, k*pi, black) for k in range(2)]


@K.model
def centrifuge_rotor():
    """The black rotor: a funnel 50 wide and 28.4 high on a stem of 10, below it the hole of 2.32 for the shaft, through its wall two holes of 11 for the tubes, along +x and -x. z = 0 is the stem's lower end."""
    from models.centrifuge_lab import filament, layers
    black = filament()
    up = 3.4
    r = lambda z: 5+20*(z-3)/20.
    body = K.revolve('rotor', K.mm([(0, 0), (5, 0),
                                    (5, up+3)]+[(r(z), up+z) for z in (6, 9, 12, 15, 18, 21)]+[(25, up+23),
                                    (25, up+25),
                                    (10+12*(25-11)/15.1, up+25)]+[(10+12*(z-11)/15.1, up+z) for z in (21, 17, 14, 11)]+[(0, up+11)]), black, 96)
    K.cut(body, _cyl('c', 0, 0, 1.16/cos(pi/32), -3, 22, black, 32))
    for s in (-1, 1):
        c = K.revolve('c', K.mm([(0, 0), (5.5/cos(pi/64), 0), (5.5/cos(pi/64), 35), (0, 35)]), black, 64)
        K.cut(body, K.move(c, (s*SLOT[0]/1e3, 0, (SLOT[1]+up)/1e3), (0, -s*SLOT[2], 0)))
    layers(body)
    return [body]


@K.model
def centrifuge_tube():
    """A 1.5 ml tube, shut: z = 0 is the lower side of its collar, the body of 10.7 hangs down 36 from it, the cap stands 3.5 over it, with its hinge at -x and its tab at +x."""
    from models.centrifuge_lab import graduated, tube_finish
    clear = graduated()
    cap = K.material('chess_frost', (.97, .957, .932), .32, clear=.50)
    tip = [(1.8*sin(radians(a)), -34.2-1.8*cos(radians(a))) for a in (0, 30, 60, 90)]
    body = K.revolve('tube',
                     K.mm(tip+[(3.4, -26.5), (4.95, -18.5), (5.15, -12), (5.3, -6), (5.35, -.8), (5.35, 0), (6.5, 0), (6.5, 1.4), (0, 1.4)]),
                     clear, 48)
    lid = K.revolve('cap', K.mm([(0, 1.42), (6.6, 1.42), (6.6, 3.1), (6.2, 3.5), (0, 3.5)]), cap, 48)
    tube_finish(body, lid)
    return [body, lid, _bx('hinge', (-9.2, -3, .2), (-6.3, 3, 2.6), cap, .3, 1), _bx('tab', (6.3, -2.5, 1.6), (9.4, 2.5, 3.2), cap, .3, 1)]
