"""Rooms and things of recordings in which the hand starts far from its work."""
from math import cos, pi, radians, sin

import numpy as np

from models import kit as K, textures as T


@K.model
def yellow_hex_pencil(length=.183, r=.0039):
    """Yellow six-sided pencil lying along x on z = 0, its point at +x, a green ferrule with a rubber at -x; rings of points every 5 mm, as the jaws hold it anywhere."""
    yellow, wood, lead, green, pink = (K.material(f'toy_table_pencil_{n}', c,
            q) for n, c, q in (('yellow', (.86, .60, .03), .35), ('wood', (.76, .56, .36), .7),
            ('lead', (.03, .03, .03), .5), ('green', (.05, .16, .07), .4), ('pink', (.70, .30, .27), .9)))
    a = length/2
    line = [(-a, r*.85), (-a+.006, r*.9), (-a+.0064, r*.98),
            (-a+.018, r*.98)]+[(x, r) for x in np.linspace(-a+.0184, a-.024, 30)]+[(a-.006, r*.30), (a, r*.08)]
    ob = K.loft('pencil', [[(x, q*cos(pi/3*k), q*sin(pi/3*k)) for k in range(6)] for x, q in line], yellow)
    for m, lo, hi in ((pink, -a-1, -a+.0062), (green, -a+.0062, -a+.0182), (wood, a-.024, a-.006), (lead, a-.006, a+1)):
        K.paint(ob, m, lambda c, n, lo=lo, hi=hi: lo < c.x < hi)
    return [K.move(ob, (0, 0, r*cos(pi/6)))]


def _wicker(path, light=(214, 190, 142), dark=(120, 92, 52)):
    """Pale basket work: strands along u that go over and under the uprights."""
    from PIL import Image
    n = 768
    v, u = np.mgrid[:n, :n]/n
    row, col = np.floor(v*24), np.floor(u*16)
    h = np.sin(pi*((v*24) % 1))*(.45+.55*np.abs(np.sin(pi*(u*16+row)/2)))
    s = np.where(((row+col) % 2) == 0, 1., .90)*(.35+.65*h)*(.92+.08*T._noise(n, n, (60, 60), 5))
    Image.fromarray((np.array(dark)+(np.array(light)-np.array(dark))*np.clip(s*1.25, 0, 1)[..., None]).astype(np.uint8)).save(path)
    return path


PEAR = [(-.0245, .0060), (-.0232, .0125), (-.0190, .0215), (-.0145, .0275), (-.0095, .0315), (-.0045, .0329), (0, .0332),
        (.0045, .0325), (.0090, .0307), (.0135, .0279), (.0180, .0248), (.0225, .0219), (.0275, .0190), (.0330, .0166),
        (.0385, .0146), (.0440, .0130), (.0500, .0104),
        (.0540, .0070), (.0555, .0025)]                    # distance from the widest place towards the stem, radius


@K.model
def pear(up=51., flat=.0020):
    """Yellow-brown pear with its stem, leaning as it stood: its axis rises `up` degrees towards +x. The widest place is over the origin; z = 0 is the underside, worn flat by `flat`, so that it stands. Points every 5 mm."""
    skin, stem = K.material('pear', (.62, .37, .11), .5), K.material('toy_table_stem', (.12, .075, .04), .8)
    a = radians(up)
    ax, side = np.array([cos(a), 0, sin(a)]), np.array([-sin(a), 0, cos(a)])
    ring = lambda s, r, n: [tuple(s*ax+r*(cos(2*pi*k/n)*np.array([0, 1, 0])+sin(2*pi*k/n)*side)) for k in range(n)]
    ob = K.loft('pear', [ring(s, r, 40) for s, r in PEAR], skin)
    low = min(v.co.z for v in ob.data.vertices)+flat
    for v in ob.data.vertices:
        v.co.z = max(v.co.z, low)
    return [K.move(K.join(ob, K.loft('stem', [ring(s, r, 8) for s, r in ((.0535, .0020), (.062, .0016), (.0710, .0022))], stem)), (0, 0, -low))]


def _fry(name, mat, length=.057, a=.0056):
    """A stick along x, its middle in the origin, a ring of points every 5 mm."""
    line = [(-length/2, a-.0018)]+[(x, a) for x in np.linspace(-length/2+.0012, length/2-.0012, 12)]+[(length/2, a-.0018)]
    return K.loft(name, [[(x, u, v) for u, v in K.rounded_rect((-q, -q), (q, q), .0024, 3)] for x, q in line], mat)


@K.model
def fry(length=.057):
    """Yellow plastic toy chip, 57 x 11 x 11 mm. Lies along x on z = 0."""
    return [K.move(_fry('fry', K.material('fry', (.95, .74, .03), .45), length), (0, 0, .0056))]


@K.model
def sand_plate(r=.1246, height=.028):
    """Big sand-coloured plate with a flat floor and a rim that rises in a curve. Stands on z = 0."""
    return [K.revolve('plate', [(0, 0), (.090, 0), (.1085, .0030), (.1185, .0130), (r, height-.001), (r-.0008, height),
                                (r-.0022, height-.0004), (.1163, .0145), (.1078, .0074), (.1040, .0050),
                                (0, .0050)], K.material('toy_table_sand', (.66, .60, .52), .5), 72)]


@K.model
def fry_cup(r=.0385, foot=.0265, height=.067, wall=.0020):
    """Lime green toy cup; a chip leans in it already and stays where it is. Stands on z = 0."""
    green, yellow = K.material('toy_table_cup_green', (.05, .42, .12), .32), K.material('fry', (.95, .74, .03), .45)
    cup = K.revolve('cup', [(0, 0), (foot, 0), (r, height), (r-wall, height), (foot-wall, .0030), (0, .0030)], green, 48)
    flat = K.move(_fry('fry_b', yellow), (-.0170, -.006, .0345), (0, 82, 12))
    return [cup, flat]


@K.model
def toy_table_things():
    """What stands further back on the toy kitchen's table, all in one, in the arm's own place: teal pans and kettle, a black pot, an orange and a blue cup, a bowl, lids. z = 0 is the table."""
    teal, black = K.material('toy_table_teal', (.01, .20, .28), .35), K.material('toy_table_pot_black', (.025, .025, .027), .35)
    steel = K.material('toy_table_lid_steel', (.60, .60, .60), .25, .9)
    orange, blue = K.material('toy_table_cup_orange', (.86, .20, .02), .35), K.material('toy_table_cup_blue', (.05, .05, .42), .35)
    red, pale = K.material('toy_table_lid_red', (.74, .05, .03), .4), K.material('toy_table_bowl_pale', (.62, .70, .50), .4)

    def cup(n, x, y, r0, r1, h, m, w=.0025, z=.0003):
        return K.move(K.revolve(n, [(0, 0), (r0, 0), (r1, h), (r1-w, h), (r0-w, .004), (0, .004)], m, 40), (x, y, z))
    parts = [cup('black_pot', .737, -.275, .062, .066, .100, black),
             cup('orange_cup', .609, -.396, .027, .040, .085, orange),
             cup('blue_cup', 1.049, -.573, .026, .036, .080, blue), cup('bowl', .545, -.440, .026, .044, .038, pale),
             cup('teal_pot', .955, -.025, .066, .070, .085, teal), cup('teal_pan', .880, -.165, .058, .062, .028, teal),
             cup('red_lid', .835, -.330, .040, .044, .010, red), cup('teal_lid', .440, -.371, .042, .046, .007, teal),
             K.move(K.revolve('kettle', [(0, 0), (.055, 0), (.060, .010), (.055, .050), (.030, .078), (.010, .086), (0, .086)], teal, 40),
                    (.985, .175, .0003)),
             K.move(K.sweep('kettle_grip',
                            K.smooth([(-.045, 0, .066), (-.040, 0, .108), (0, 0, .124), (.040, 0, .108), (.045, 0, .066)], 5),
                            K.circle(.005, 10), steel), (.985, .175, .0003), (0, 0, 40)),
             K.sweep('pot_grip', K.smooth([(.742, -.3415, .088), (.750, -.375, .092), (.762, -.425, .094)], 4), K.circle(.007, 10), steel)]
    for i, (x, y, r, m) in enumerate(((.538, -.446, .017, K.material('toy_table_lemon', (.88, .70, .04), .5)),
            (.556, -.428, .016, K.material('toy_table_lime_fruit', (.12, .40, .05), .5)))):
        parts.append(K.move(K.revolve(f'fruit_{i}', [(r*sin(pi*k/12), -r*cos(pi*k/12)) for k in range(13)], m, 20), (x, y, .0052+r)))
    tape = K.material('toy_table_tape', (.02, .02, .02), .5)
    parts += [K.box(f'tape_{i}', (x-.009, y-.007, .0001), (x+.009, y+.007, .0004),
                    tape) for i, (x, y) in enumerate(((.774, -.112), (.820, -.114), (.728, -.124)))]
    return parts


@K.model
def wooden_disc(colour='yellow', r=.0193, height=.0140, hole=.0027):
    """Thick wooden disc with rounded edges and a small hole. Lies on z = 0."""
    mat = K.material(f'toy_table_disc_{colour}', dict(yellow=(.90, .74, .01), blue=(.012, .055, .42))[colour], .45)
    ob = K.revolve('disc', [(0, 0), (r-.0022, 0), (r-.0007, .0007), (r, .0022), (r, .0060), (r, .0080), (r, height-.0022),
                            (r-.0007, height-.0007), (r-.0022, height), (0, height)], mat, 48)
    K.cut(ob, K.extrude('bore', K.circle(hole, 16), -.01, height+.01, K.material('toy_table_bore', (.10, .07, .02), .8)))
    return [ob]


def _charuco(path):
    """14 x 9 squares of 20 mm, black at the corner; in each white one a mark of 15 mm, 5 x 5 bits in a black frame (the dictionary DICT_5X5_100, marks 0 to 62)."""
    from PIL import Image
    bits = ('145b2bc01c06e61af0edd10395f71aeb5241d4082d0d3d7ec0e2146b10d61321313fa513cee031a2dac01e62b1105e71661fcfca8051e37f097a7580bea26f0f64dc41061de812dda75'
            '150e44016b0ca10ba12de19cd0231a599721c3ce8b022424603b9672024223b027376e0368873040d0ce04aaac804643ba07a6fea0998aac082d10109aad1d0863c720ad28250a52f9e'
            '0d849f70c309d90da7e310e9627a0e9b9970f948060f591250f6b7d711b58e411ad27911e380b116944512ffb4a158cb8d15987f01422fdf14e1227156df22173dbf1164c93c17cbb86')
    c, edge, k = 84, 26, 0                               # pixels in a square, 6.3 mm of white around
    im = np.full((9*c, 14*c), 236, np.uint8)
    for j in range(9):
        for i in range(14):
            q = im[j*c:(j+1)*c, i*c:(i+1)*c]
            if (i+j) % 2 == 0:
                q[:] = 14
                continue
            mark = np.zeros((7, 7), np.uint8)
            mark[1:6, 1:6] = np.array([int(b) for b in f'{int(bits[7*k:7*k+7], 16):025b}']).reshape(5, 5)
            q[10:73, 10:73] = np.where(np.kron(mark, np.ones((9, 9), np.uint8)), 236, 14)
            k += 1
    Image.fromarray(np.pad(im, edge, constant_values=236)).convert('RGB').save(path)
    return path


@K.model
def printed_charuco_board(length=.2928, width=.1928, thick=.0050, under=.0098):
    """Board with a printed pattern of squares and marks, 14 x 9 squares of 20 mm, on a smaller black plate and a grey clamp. Its top is z = 0, x its long side."""
    a, b = length/2, width/2
    mat = K.material('toy_table_charuco', rough=.55, image=_charuco(K.TEX/'toy_table_charuco.png'))
    black, grey = K.material('toy_table_board_edge', (.02, .02, .022), .6), K.material('toy_table_clamp', (.23, .23, .24), .5)
    top = K.extrude('board', K.rounded_rect((-a, -b), (a, b), .008, 6), -thick, 0, mat)
    K.fit_uv(top, (-a, -b), (a, b))
    K.paint(top, black, lambda c, n: n.z < .5)
    return [top, K.box('under', (-a+.004, -b+.004, -under), (a-.004, b-.004, -thick-.0002), black),
            K.box('clamp', (-.055, b+.0005, -under), (-.012, b+.022, -.0040), grey, .002, 2)]


@K.model
def clear_cup(foot=.0265, neck=.0315, ledge=.0335, r=.0466, step=.0630, height=.1080, wall=.0020):
    """Clear plastic cup, drawn pale and solid: a narrow lower part, a ledge, a wide upper part. Stands on z = 0."""
    clear = K.material('toy_table_clear', (.62, .64, .68), .12)
    return [K.revolve('cup', [(0, .0012), (foot-.004, .0012), (foot-.003, 0), (foot-.001, 0), (foot, .001),
                              (neck, step-.002), (ledge, step), (r-.0010, height-.004), (r, height-.0030),
                              (r, height-.0008), (r-.0008, height), (r-.0026, height),
                               (ledge-wall, step+.0010), (neck-wall, step-.0015), (foot-wall, .0040), (foot-wall-.0015, .0030), (0, .0030)], clear, 56)]


@K.model
def pencil_white_cup(r=.0448, foot=.0300, height=.1085, wall=.0013):
    """White paper cup with a rolled rim. Stands on z = 0."""
    at = lambda z: foot+(r-.0025-foot)*z/height
    zs = [.0, .015, .030, .045, .060, .075, .090, height-.003]
    return [K.revolve('cup', [(0, .004), (foot-.003, .004),
                              (foot-.002, 0)]+[(at(z), z) for z in zs]+[(r-.0006, height-.0026), (r, height-.0013),
                              (r-.0006, height), (r-.0024, height),
                              (r-.0036, height-.003)]+[(at(z)-wall, z) for z in zs[-2:0:-1]]+[(at(.006)-wall, .0062),
                              (0, .0062)], K.material('toy_table_paper', (.86, .86, .85), .6), 56)]


def _pegs(path):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (1000, 192), (222, 188, 134))
    d, font = ImageDraw.Draw(im), ImageFont.load_default(150)
    for i, c in enumerate(((52, 74, 160), (44, 130, 62), (210, 180, 50), (222, 92, 38), (196, 44, 34))):
        t = Image.new('L', (190, 190))
        ImageDraw.Draw(t).text((95, 92), str(i+1), fill=255, font=font, anchor='mm')
        im.paste(c, (5+200*i, 0), t.rotate(90))
    im.save(path)
    return path


@K.model
def narrow_peg_board(length=.250, width=.048, thick=.0150):
    """Narrow wooden board with the numbers 1 to 5 and a peg at each, the pegs longer from 1 to 5. Stands on z = 0, 1 at -x."""
    a, b = length/2, width/2
    pale, face = K.material('toy_table_peg_wood', (.72, .50, .25), .6), K.material('toy_table_peg_face', rough=.6, image=_pegs(K.TEX/'toy_table_pegs.png'))
    ob = K.fit_uv(K.box('board', (-a, -b, 0), (a, b, thick), face, .0015, 1), (-a, -b), (a, b))
    K.paint(ob, pale, lambda c, n: n.z < .5)
    return [ob]+[K.move(K.extrude(f'peg_{i}', K.circle(.0028, 14), thick+.0002, thick+.008+.010*(i+1), pale), (-a+(i+.5)*length/5, 0, 0)) for i in range(5)]


def _yellow_wood(path, n=1024, seed=6):
    """Fine short pores along the picture's width on a warm yellow; repeats on all sides."""
    from PIL import Image
    rng = np.random.default_rng(seed)
    f = np.fft.rfft2(rng.normal(size=(n, n)))
    u, v = np.fft.rfftfreq(n)*n, np.abs(np.fft.fftfreq(n))[:, None]*n
    fine, broad = (np.fft.irfft2(f*np.exp(-(u/a)**2-(v/b)**2), s=(n, n)) for a, b in ((9., 160.), (2., 9.)))
    q = .5*fine/fine.std()+.8*broad/broad.std()
    rgb = np.array([206, 150, 44])*(1+.035*np.clip(q, -2.5, 2.5))[..., None]
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(path)
    return path


@K.model
def pencil_meeting_table(z=-.043, front=.293, back=1.220, y0=-2.7, y1=1.95, ground=-.76, h=1.95):
    """Meeting place beside an office kitchen: a long yellow wooden table, dark chairs behind it, a glass wall with yellow frames, two black fridges, a kitchen counter further back.
    x points away from the arm across the table, y along it, z = 0 is the arm's foot."""
    top = K.material('toy_table_yellow_wood', rough=.32, image=_yellow_wood(K.TEX/'toy_table_yellow_wood.png'))
    edge, white = K.material('toy_table_table_edge', (.52, .26, .04), .45), K.material('toy_table_wall_white', (.80, .81, .82), .7)
    frame, dark = K.material('toy_table_frame_yellow', (.62, .47, .02), .45), K.material('toy_table_carpet', (.045, .046, .050), .95)
    tile, black = K.material('toy_table_tile', (.66, .60, .48), .35), K.material('toy_table_black', (.012, .012, .014), .85)
    gloss, glass = K.material('toy_table_fridge', (.012, .012, .014), .15), K.material('toy_table_pane', (.17, .24, .26), .10)
    net, grey = K.material('toy_table_chair_net', (.055, .057, .062), .9), K.material('toy_table_door_grey', (.10, .105, .115), .6)
    steel, lamp = K.material('toy_table_front_grey', (.55, .56, .57), .4), K.material('toy_table_tube', (1., .99, .96), .5, emit=30.)
    day, ceiling = K.material('toy_table_day', (.80, .92, 1.), .5, emit=9.), K.material('toy_table_ceiling_pale', (.50, .50, .50), .9)
    bin_ = K.material('toy_table_bin', (.07, .065, .12), .6)
    board = K.slab('table', (front, y0, z-.028), (back, y1, z), top, .9, .002, 1)
    K.paint(board, edge, lambda c, n: abs(n.z) < .5)
    parts = [board]
    for i, y in enumerate((y0+.35, (y0+y1)/2, y1-.35)):
        parts += [K.box(f'leg_{i}', (front+.28, y-.05, ground+.03), (back-.28, y+.05, z-.0282), black),
                  K.box(f'foot_{i}', (front+.10, y-.06, ground), (back-.10, y+.06, ground+.0298), black)]
    # chairs along the far side, their backs to the room
    for i, y in enumerate((-2.0, -1.08, -.17, .72)):
        rows = [[(1.50+.05*t+q+.045*(1-u*u), y+u*w, v) for u in np.linspace(-1, 1, 9)] for t, q, w, v in ((0, 0, .20, -.26),
                (.4, 0, .225, -.16), (.8, 0, .225, -.02), (1, 0, .19, .045))]
        parts.append(K.loft(f'chair_back_{i}', [r+[(x+.022, p, v) for x, p, v in r[::-1]] for r in rows], net))
        parts += [K.box(f'chair_seat_{i}', (1.22, y-.23, ground+.42), (1.66, y+.23, ground+.48), net, .02, 2),
                  K.box(f'chair_spine_{i}', (1.60, y-.03, ground+.4805), (1.625, y+.03, -.20), black),
                  K.box(f'chair_post_{i}', (1.42, y-.03, ground+.06), (1.48, y+.03, ground+.4195), black),
                  K.box(f'chair_foot_{i}', (1.20, y-.25, ground+.0003), (1.70, y+.25, ground+.0598), black, .01, 1)]
    # the wall with yellow frames: white below and glass above, and the other way round beside the passage
    X, mid = 2.72, .20
    posts = (-.44, .53, 1.53, 2.75)
    for i, y in enumerate(posts):
        parts.append(K.box(f'post_{i}', (X-.03, y-.025, ground), (X+.03, y+.025, h), frame))
    for i, (a, b) in enumerate(zip(posts, posts[1:])):
        lo, hi = (glass, white) if i != 1 else (white, glass)
        parts += [K.box(f'low_{i}', (X-.012, a+.0252, ground), (X+.012, b-.0252, mid-.02), lo),
                  K.box(f'rail_{i}', (X-.03, a+.0252, mid-.0198), (X+.03, b-.0252, mid+.0198), frame),
                  K.box(f'high_{i}', (X-.012, a+.0252, mid+.02), (X+.012, b-.0252, h), hi)]
    parts += [K.box(f'bin_{i}', (X-.42, y, ground), (X-.10, y+.34, .02-.05*i), m, .015, 1) for i, (y, m) in enumerate(((1.12, bin_), (.72, grey)))]
    # the fridges, the panel before them, the wall with a door
    parts += [K.box('fridge_a', (3.42, -3.2, ground+.01), (4.33, -2.42, 1.02), gloss, .008, 1),
              K.box('fridge_b', (4.36, -3.2, ground+.01), (5.28, -2.42, 1.02), gloss, .008, 1),
              K.box('over', (2.95, -3.2, 1.05), (5.35, -2.45, h), black),
              K.box('panel', (2.74, -3.2, ground), (2.94, -2.30, h), black),
              K.box('wall_a', (2.15, -2.48, ground), (2.739, -2.38, h), white),
              K.box('door', (1.70, -2.47, ground), (2.149, -2.40, h), grey),
              K.box('wall_b', (-2.4, -2.48, ground), (.20, -2.38, h), white),
              K.box('room_glass', (.201, -2.45, ground), (1.699, -2.43, h), glass)]
    parts += [K.box(f'grip_{i}', (x, -2.4195, -.45), (x+.02, -2.38, .85), steel, .004,
                    1) for i, x in enumerate((3.84, 3.89, 4.78, 4.83))]+[K.box('note', (2.36, -2.3798, .55),
                    (2.52, -2.377, .78), K.material('toy_table_note', (.90, .90, .88), .7))]
    parts += [K.box('kitchen', (5.6, -3.55, ground), (9.4, -2.95, .12), steel, .004, 1),
              K.box('kitchen_top', (5.58, -3.55, .1202), (9.42, -2.92, .16), black),
              K.box('cupboards', (5.6, -3.55, .75), (9.4, -3.20, 1.45), grey),
              K.box('kitchen_wall', (5.4, -3.65, ground), (10., -3.552, h), white)]
    parts += [K.box(f'mat_{i}', (x, -2.35+.1*i, ground+.0003), (x+1.3, -1.70+.1*i, ground+.010), black) for i, x in enumerate((3.3, 5.6, 7.4))]
    parts += [K.box('carpet', (-2.5, -3.7, ground-.05), (2.65, 4.0, ground-.0002), dark),
              K.box('tiles', (2.6502, -3.7, ground-.05), (10.1, 4.0, ground-.0002), tile),
              K.box('ceiling', (-2.5, -3.7, h+.0003), (10.1, 4.0, h+.06), ceiling),
              K.box('wall_left', (-2.5, 3.9, ground), (10.1, 3.98, h), white),
              K.box('wall_back', (-2.5, -3.6, ground), (-2.42, 3.899, h), white),
              K.box('daylight', (10.0, -2.9, ground), (10.08, 3.899, h), day)]
    parts += [K.box(f'tube_{i}', (x, y, h-.04), (x+.10, y+1.5, h-.010), lamp) for i, (x, y) in enumerate(((.55, -1.7), (1.9, .3), (4.4, -1.6)))]
    return K.cut_up(parts)


@K.model
def black_tape(r=.0530, core=.0330, width=.0480):
    """Roll of black tape on a white core that stands on its edge on z = 0, its axis along x."""
    black, paper = K.material('toy_table_tape_black', (.022, .022, .024), .5), K.material('toy_table_tape_core', (.72, .72, .74), .7)
    line = lambda q: [(x, q*cos(2*pi*k/72), q*sin(2*pi*k/72)+r) for k in range(72) for x in (0,)]
    rows = [[(x, y, z) for _, y, z in line(q)] for x, q in ((-width/2, core), (-width/2, r-.001), (-width/2+.001, r),
            (width/2-.001, r), (width/2, r-.001), (width/2, core))]
    import bmesh
    bm = bmesh.new()
    vs = [[bm.verts.new(p) for p in row] for row in rows]
    for i, row in enumerate(vs):
        nxt = vs[(i+1) % len(vs)]
        for k in range(72):
            j = (k+1) % 72
            bm.faces.new((row[k], row[j], nxt[j], nxt[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = K._object('tape', bm, black)
    return [K.paint(ob, paper, lambda c, n: np.hypot(c.y, c.z-r) < core+.0005)]


@K.model
def pencil_soup_bowl(r=.0910, height=.0470, foot=.0460, wall=.0074):
    """White soup bowl with a wide rim that slopes by 30 degrees. Stands on z = 0; rings of points every 4 mm on its rim."""
    white = K.material('toy_table_glass_white', (.80, .80, .79), .18)
    top = height-wall*cos(radians(32))
    way = [(foot, .0030), (.0520, .0070), (.0600, .0160), (.0680, .0255),
           (.0745, .0312)]+[(q, .0312+(q-.0745)*(top-.0312)/(r-.0020-.0745)) for q in (.0785, .0825, .0865, r-.0020)]
    way = np.array(way)
    d = np.gradient(way, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]]/np.linalg.norm(d, axis=1)[:, None]
    inner = way+n*wall
    return [K.revolve('bowl', [(0, .0012), (foot-.0060, .0012), (foot-.0050, 0),
                               (foot-.0015, 0)]+[tuple(p) for p in way]+[(r-.0002, top+.0010),
                               (r-.0006, top+.0026)]+[tuple(p) for p in inner[::-1][:-1]]+[(foot-.001, .0058),
                               (0, .0058)], white, 64)]


def _bowl_seat():
    """What holds the bowl in the upper rack, in the arm's own place: a wire under its rim, one before it, two short prongs behind its foot."""
    m = K.material('toy_table_rack_lacquer', (.016, .016, .018), .35)
    c, a = np.array([.7958, .1866]), np.radians(-6.8)
    x, y = np.array([cos(a), sin(a)]), np.array([-sin(a), cos(a)])
    at = lambda u, v, z: (*(c+u*x+v*y), z)
    parts = [K.sweep(f'wire_{i}', [at(-.100, v, z), at(0, v, z), at(.13, v, z)], K.circle(.0022, 10), m,
                     (0, 0, 1)) for i, (v, z) in enumerate(((-.0016, .2824), (.0047, .2766)))]
    return parts+[K.sweep(f'prong_{i}', [at(u, .0707, .2778), at(u, .0707, .31), at(u, .0707, .345)], K.circle(.0022, 10),
                          m, (0, 1, 0)) for i, u in enumerate((-.022, .036))]+[K.sweep('wire_back',
                          [at(-.100, .0707, .2752), at(0, .0707, .2752), at(.13, .0707, .2752)], K.circle(.0022, 10), m,
                          (0, 0, 1))]


def _sign(path):
    """Framed board with a saying in hand letters."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (640, 640), (214, 214, 208))
    d = ImageDraw.Draw(im)
    for text, size, y in (('THE DISHES ARE', 74, 60), ('LOOKING AT ME', 74, 230), ('dirty AGAIN', 96, 400)):
        d.text((320, y), text, font=ImageFont.load_default(size), fill=(40, 40, 42), anchor='ma')
    im.save(path)
    return path


@K.model
def rack_kitchen(ground=-.80, h=1.62):
    """Kitchen corner: an L of grey stone, up the walls too, maple cupboards below and above, a black dish rack of two levels, a steel sink with its tap. Built along the counter (x to the wall behind the rack, y along it,
    z = 0 the arm's base), then turned into the arm's own axes. The stone's top is at -.030, its fronts at x = .291 and y = .322."""
    from models.copper_pot_kitchen import _grey_granite, _plank, _pull
    top, under, back, left, end = -.030, -.062, .910, 1.060, -.940
    stone, maple = K.material('granite_grey', rough=.35, image=_grey_granite(K.TEX/'granite_grey.jpg')), K.material('cabinet_maple', (.72, .56, .38), .5)
    steel, dark = K.material('steel_brushed', (.62, .61, .58), .32, .85), K.material('kitchen_black', (.022, .022, .025), .35)
    paint = K.material('flat_wall', (.70, .68, .64), .85)
    white, clear = K.material('toy_table_plate', (.86, .86, .84), .2), K.material('toy_table_lid_clear', (.52, .53, .58), .15)
    lack = K.material('toy_table_rack_lacquer', (.016, .016, .018), .35)
    violet, lilac = K.material('toy_table_violet', (.16, .10, .42), .3), K.material('toy_table_lilac', (.62, .58, .78), .35)
    blue, orange = K.material('toy_table_soap', (.05, .09, .48), .2), K.material('toy_table_orange', (.85, .28, .10), .5)
    red = K.material('toy_table_red', (.62, .02, .05), .35)
    z = top+.0003
    # stone with the sink cut into it, splash boards
    plate = K.extrude('counter',
                      [(-1.10, .322), (.291, .322), (.291, end+.0004), (back-.0004, end+.0004), (back-.0004, left-.0004), (-1.10, left-.0004)],
                      under, top, stone, .006, 3)
    K.cut(plate, K.extrude('sink_cut', K.rounded_rect((.375, -.472), (.758, .012), .02, 5), -.2, .2, stone))
    sink = K.extrude('sink', K.rounded_rect((.367, -.480), (.766, .020), .028, 5), -.240, under-.0004, K.material('sink_steel', (.30, .30, .30), .35, .7))
    K.cut(sink, K.extrude('sink_hole', K.rounded_rect((.375, -.472), (.758, .012), .02, 5), -.232, .2, sink.data.materials[0], .012, 3))
    parts = [K.box_uv(plate, .62), sink,
             K.box_uv(K.box('splash_back', (back, end, top+.0002), (back+.020, left+.020, .5595), stone), .62),
             K.box_uv(K.box('splash_left', (-1.10, left, top+.0002), (back-.0002, left+.020, .5595), stone), .62),
             K.box_uv(K.box('splash_end', (.300, end+.0004, top+.0002), (back-.0004, end+.016, .058), stone, .001, 1), .62)]
    # cupboards below: two rows of fronts that meet in the corner
    parts += [K.box('body_right', (.330, end+.0004, ground+.09), (back-.0002, .3400, -.2404), maple),
              K.box('body_face', (.330, end+.0004, -.2402), (.350, .3400, under-.0004), maple),
              K.box('body_left', (-1.10, .3610, ground+.09), (back-.0002, left-.0002, under-.0004), maple),
              K.box('skirt_right', (.380, end+.0004, ground), (.400, .3400, ground+.0898), dark),
              K.box('skirt_left', (-1.10, .4000, ground), (.330, .4200, ground+.0898), dark)]
    for i, (a, b) in enumerate(((-.935, -.480), (-.476, .015), (.019, .312))):
        parts += [K.box(f'drawer_{i}', (.311, a, -.225), (.3298, b, -.070), maple, .0012, 2),
                  K.box(f'door_{i}', (.311, a, ground+.10), (.3298, b, -.229), maple, .0012, 2),
                  _pull(f'bar_{i}', (.281, (a+b)/2-.09, -.140), (.281, (a+b)/2+.09, -.140), (-1, 0, 0), steel),
                  _pull(f'bar_low_{i}', (.281, b-.05, -.45), (.281, b-.05, -.27), (-1, 0, 0), steel)]
    for i, (a, b) in enumerate(((-1.09, -.66), (-.656, -.20), (-.196, .285))):
        parts += [K.box(f'left_drawer_{i}', (a, .342, -.225), (b, .3608, -.070), maple, .0012, 2),
                  K.box(f'left_door_{i}', (a, .342, ground+.10), (b, .3608, -.229), maple, .0012, 2)]
    # cupboards above, the wooden side of the refrigerator with the framed saying
    parts += [K.box('high_right', (.602, end+.0004, .5600), (back+.02, left+.02, 1.35), maple),
              K.box('high_left', (-1.10, .752, .5600), (.6016, left+.02, 1.35), maple),
              K.box('panel', (.180, end-.020, ground), (back+.02, end, h-.002), maple, .001, 1)]
    for i, (a, b) in enumerate(((-.935, -.560), (-.556, -.180), (-.176, .285), (.289, .745))):
        parts += [K.box(f'high_door_{i}', (.583, a, .5560), (.6018, b, 1.34), maple, .0012, 2), _pull(f'high_bar_{i}',
                        (.553, (a if i % 2 else b)+(.05 if i % 2 else -.05), .600),
                        (.553, (a if i % 2 else b)+(.05 if i % 2 else -.05), .760), (-1, 0, 0), steel)]
    for i, (a, b) in enumerate(((-1.09, -.56), (-.556, .010), (.014, .580))):
        parts.append(K.box(f'high_left_door_{i}', (a, .733, .5560), (b, .7518, 1.34), maple, .0012, 2))
    sign = K.box('sign', (.270, end+.0003, .195), (.560, end+.020, .450), K.material('toy_table_sign_wood', (.33, .20, .11), .6), .001, 1)
    parts += [sign, K.box('fridge', (.120, end-.760, ground+.02), (back, end-.0204, .95), K.material('fridge_steel', (.46, .44, .41), .36, .8), .01, 2)]
    parts.append(K.fit_uv(K.box('sign_text', (.282, end+.0204, .207), (.548, end+.0216, .438),
                                K.material('toy_table_sign', rough=.6, image=_sign(K.TEX/'toy_table_sign.jpg'))), (.282,
                                .207), (.548, .438), (0, 2), flip=True))
    # the rack: two frames, wires, a tray under each level
    x0, x1, y0, y1 = .632, .875, .198, .600
    bar = lambda name, pts, r=.0045, side=(0, 0, 1): K.sweep(name, pts, K.circle(r, 12), lack, up=side)
    for i, y in enumerate((y0, y1)):
        parts.append(K.sweep(f'frame_{i}', K.smooth([(x0-.020, y, z+.0045), (x0-.004, y, .060), (x0, y, .200),
                (x0, y, .330), (x0+.030, y, .352), (x1-.030, y, .352), (x1, y, .330), (x1, y, .200),
                (x1, y, z+.0045)], 5), K.circle(.0055, 12), lack, up=(0, 1, 0)))
    for i, (x, zz) in enumerate(((x0, .2790), (x1, .2790), (x0, .310), (x0-.002, .060), (x1, .060))):
        parts.append(bar(f'rail_{i}', [(x, y0, zz), (x, .5*(y0+y1), zz), (x, y1, zz)], .0040))
    for i, y in enumerate(np.linspace(y0+.040, y1-.030, 11)):
        parts.append(bar(f'low_wire_{i}', [(x0, y, .060), (.5*(x0+x1), y, .054), (x1, y, .060)], .0018))
    for i, y in enumerate((.226, .254, .282, .310, .462, .490, .518, .546, .574)):
        parts.append(bar(f'high_wire_{i}', [(x0, y, .2790), (.5*(x0+x1), y, .2766), (x1, y, .2790)], .0020))
    parts += [K.box('tray_high', (x0-.030, y0+.010, .246), (x1-.010, y1-.010, .254), clear, .003, 2),
              K.box('tray_low', (x0-.030, y0+.010, .020), (x1-.010, y1-.010, .030), clear, .003, 2),
              K.box('mat', (x0-.052, y0-.020, z), (x1+.010, y1+.040, z+.0030), dark, .001, 1)]
    grid = [bar(f'end_{i}', [(x, y0-.012, .060), (x, y0-.012, .180), (x, y0-.012, .300)], .0015,
                (0, 1, 0)) for i, x in enumerate(np.linspace(x0+.030, x1-.030, 7))]+[bar(f'end_cross_{i}',
                [(x0+.004, y0-.0155, zz), (.75, y0-.0155, zz), (x1-.004, y0-.0155, zz)],
                .0015) for i, zz in enumerate((.062, .110, .160, .210, .260, .298))]
    parts += grid
    # dishes that stay in the rack
    dish = lambda name, r, deep, mat: K.revolve(name,
            [(0, 0), (r*.60, 0), (r*.66, .004), (r, deep-.002), (r-.001, deep), (r-.004, deep), (r*.64, .0065), (0, .0055)],
            mat, 48)
    for name, r, deep, mat, foot, lean in (('plate_big', .132, .022, white, (.752, .510), 22),
            ('plate_violet', .104, .024, violet, (.735, .478), 27), ('plate_small', .100, .030, white, (.760, .452), 20)):
        a = radians(90-lean)                             # its rim stands on the wires, its face looks towards -y and up
        parts.append(K.move(dish(name, r, deep, mat), (foot[0], foot[1]+deep*sin(a)+r*cos(a), .2815+r*sin(a)-deep*cos(a)), (90-lean, 0, 0)))
    cup = lambda name, r0, r1, height, mat: K.revolve(name, [(0, 0), (r0, 0), (r1, height), (r1-.003, height), (r0-.003, .004), (0, .004)], mat, 36)
    over = cup('mug_over', .036, .043, .088, white)
    K.paint(over, red, lambda c, n: n.z < -.9 and np.hypot(c.x, c.y) < .022)
    parts += [K.move(over, (.700, .262, .3705), (180, 0, 0)),
              K.move(cup('mug_low', .036, .040, .085, white), (.690, .262, .0630)),
              K.move(cup('tub_low', .070, .088, .075, clear), (.745, .500, .0630)),
              K.move(K.box('tub_goods', (-.04, -.03, 0), (.04, .03, .030), orange, .005, 2), (.745, .500, .0672), (0, 0, 20))]
    caddy = K.box('caddy', (.785, .090, .150), (.880, .175, .285), lack, .004, 2)
    K.cut(caddy, K.box('caddy_room', (.789, .094, .156), (.876, .171, .40), lack))
    parts += [caddy, K.box('knife', (.805, .150, .158), (.835, .168, .375), dark, .005, 2),
              K.sweep('spoon', [(.850, .125, .158), (.852, .120, .28), (.856, .110, .36)], K.circle(.005, 12), steel, up=(0, 1, 0)),
              K.box('spatula', (.858, .098, .158), (.866, .106, .330), dark, .001, 1),
              K.box('spatula_leaf', (.855, .085, .3304), (.863, .135, .420), K.material('toy_table_teal', (.10, .52, .62), .4), .003, 1),
              K.box('spatula_red', (.890, .060, .30), (.900, .150, .41), red, .003, 1),
              K.box('spatula_red_grip', (.890, .098, .1605), (.898, .108, .2998), red, .001, 1)]
    # soap, tap, the box with the sponge, jug and cup beyond the sink, a black mug in it
    soap = K.revolve('soap', [(0, 0), (.044, 0), (.048, .010), (.048, .0600), (.048, .0625), (.048, .130), (.040, .180),
                              (.018, .228), (.014, .232), (.014, .245), (0, .245)], clear, 40)
    K.paint(soap, blue, lambda c, n: c.z < .061)
    tap = K.join(K.revolve('tap', [(0, 0), (.026, 0), (.026, .010), (.020, .014), (.020, .110), (0, .110)], steel,
                           32), K.sweep('spout',
                           K.smooth([(0, 0, .108), (0, 0, .270), (-.030, 0, .335), (-.090, 0, .350), (-.145, 0, .320), (-.165, 0, .250)], 7),
                           K.circle(.0135, 20), steel, up=(0, 1, 0)))
    parts += [K.move(soap, (.842, -.085, z)), K.move(K.revolve('soap_cap',
                            [(0, .2452), (.017, .2452), (.017, .272), (.006, .275), (.006, .290), (0, .290)],
                            K.material('toy_table_teal', (.10, .52, .62), .4), 24), (.842, -.085, z)), K.move(tap, (.850,
                            -.265, z)),
              K.move(K.box('sponge_box', (-.070, -.045, 0), (.070, .045, .034), clear, .008, 2), (.735, .110, z), (0, 0, 12)),
              K.move(K.box('sponge', (-.045, -.030, 0), (.045, .030, .016), blue, .004, 1), (.735, .110, z+.0343), (0, 0, 20)),
              K.move(K.revolve('jug', [(0, 0), (.055, 0), (.066, .130), (0, .130)], clear, 40), (.455, -.600, z)),
              K.move(K.revolve('jug_top', [(0, .1302), (.068, .1302), (.076, .235), (.070, .245), (0, .245)], lilac, 40), (.455, -.600, z)),
              K.sweep('jug_ear',
                      K.smooth([(.455, -.668, z+.225), (.455, -.720, z+.220), (.455, -.725, z+.120), (.455, -.700, z+.060)], 5),
                      K.circle(.009, 12), lilac, up=(1, 0, 0)), K.move(cup('sink_mug', .036, .042, .095, dark),
                      (.560, -.300, -.2318)), K.move(cup('dark_cup', .033, .036, .100, dark), (.780, -.800, z))]
    # what stood along the other wall
    for i, (x, y, r, tall) in enumerate(((-.330, .955, .038, .300), (-.225, .925, .038, .290), (-.120, 1.005, .036, .270), (.010, 1.010, .032, .285))):
        parts.append(K.move(K.revolve(f'bottle_{i}',
                                      [(0, 0), (r, 0), (r, tall*.62), (.014, tall*.80), (.014, tall), (0, tall)],
                                      K.material('toy_table_bottle_dark', (.030, .040, .016), .15), 32), (x, y, z)))
        parts.append(K.move(K.box(f'bottle_label_{i}', (-r*.6, -r-.002, .05), (r*.6, -r*.82, tall*.45),
                                  K.material('toy_table_bottle_label', (.55, .56, .44), .6)), (x, y, z)))
    parts += [K.move(K.revolve('flask', [(0, 0), (.035, 0), (.035, .165), (.030, .175), (0, .175)], lilac, 32), (.075, .885, z)),
              K.move(K.revolve('flask_cap', [(0, .1752), (.031, .1752), (.031, .200), (0, .200)], dark, 32), (.075, .885, z)),
              K.move(cup('tub', .045, .058, .050, clear), (.110, .660, z)),
              K.move(cup('glass', .038, .040, .038, K.material('toy_table_smoke', (.10, .095, .085), .15)), (.292, .550, z)),
              K.move(cup('bowl_white', .030, .058, .050, white), (.440, .640, z)),
              K.move(cup('steel_cup', .032, .038, .170, steel), (.560, .725, z)),
              K.box('tray_white', (.200, .880, z), (.420, .985, z+.035), K.material('toy_table_tray_pale', (.62, .66, .72), .4), .010, 2),
              K.box('bag_blue', (.560, .800, z), (.700, .960, z+.270), blue, .030, 4),
              K.box('bag_orange', (.470, .800, z), (.5590, .900, z+.110), K.material('toy_table_bag', (.75, .33, .22), .6), .025, 4),
              K.sweep('cable',
                      K.smooth([(-.25, .60, z+.0035), (-.05, .60, z+.0035), (.05, .70, z+.0035), (-.05, .56, z+.0035), (-.22, .50, z+.0035)], 6),
                      K.circle(.0032, 10), dark, up=(0, 0, 1)), K.box('machine', (-.62, .70, z), (-.38, 1.00, z+.24), dark,
                      .012, 2)]
    # room
    x0, x1, y0, y1 = -2.0, back+.0204, -2.2, left+.0204
    floor = K.material('floor_oak', rough=.45, image=_plank(K.TEX/'floor_oak.jpg'))
    parts += [K.box_uv(K.box('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground-.0002), floor), .8),
              K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), paint),
              K.box('wall_back', (x1, y0, ground), (x1+.1, y1+.1, h-.0002), paint),
              K.box('wall_left', (x0-.1, y1, ground), (x1-.0002, y1+.1, h-.0002), paint),
              K.box('wall_right', (x0-.1, y0-.1, ground), (x1, y0, h-.0002), paint),
              K.box('wall_front', (x0-.1, y0+.0002, ground), (x0, y1-.0002, h-.0002), paint),
              K.box('lamp', (-.75, -.70, h-.05), (-.35, .10, h-.0004), K.material('toy_table_tube', (1., .99, .96), .5, emit=30.))]
    return [K.move(p, (0, 0, 0), (0, 0, -13.1)) for p in parts]+_bowl_seat()
