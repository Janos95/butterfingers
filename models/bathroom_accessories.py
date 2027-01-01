"""Things of the hard tasks with clear parts: the tissue box with its clear lid, and the bathroom with the two toothbrushes. Models are prefixed bath_."""
from math import atan2, cos, degrees, pi, sin

import numpy as np

from models import kit as K, textures as T
from models.room import GROUND


def _corners(x0, y0, x1, y1, radii, n=7):
    """Rectangle, counter-clockwise from its lower left corner, every corner with a radius of its own."""
    out = []
    for (cx, cy, a0), r in zip(((x0, y0, 180), (x1, y0, 270), (x1, y1, 0), (x0, y1, 90)), radii):
        cx, cy = cx+(r if a0 in (180, 90) else -r), cy+(r if a0 in (180, 270) else -r)
        out += [(cx+r*cos(np.radians(a0+90*k/n)), cy+r*sin(np.radians(a0+90*k/n))) for k in range(n+1)]
    return out


# The tissue box, fitted to eight wrist frames (3 to 5 mm). Origin: middle of its foot print on the table, long side along x, front at -y.
RIM, LEDGE, WALL, STEP = .1250, .0050, .0022, .0024      # rim over the table; the lid's place below the rim; wall; width of the ledge
DIV, HALF = .0127, .0015                                 # the long divider's middle and half thickness


def _shell(z):
    """Half length, half width and corner radius of the outside at a height; the walls lean out upwards."""
    t = (z-.006)/(RIM-.006)
    return .0905+.0120*t, .0580+.0120*t, .0210+.0060*t


@K.model
def pale_tissue_box():
    """Pale green-white plastic box with three open compartments: a long one at the front (-y), with a narrow ledge all round for the lid, two small ones behind."""
    white, foot = K.material('bath_box_white', (.845, .870, .800), .34), K.material('bath_box_foot', (.42, .27, .14), .4)

    n = 7

    def ring(z, d):
        a, b, r = _shell(z)
        return [(x, y, z) for x, y in _long(_corners(-a+d, -b+d, a-d, b-d, [r-d]*4, n), n, (12, 8))]
    body = K.loft('box', [ring(.0060, .0070), ring(.0068, .0040), ring(.0090, .0014), ring(.0130, 0), ring(.0400, 0),
                          ring(.0800, 0), ring(RIM-.0008, 0), ring(RIM, .0006)], white)

    def front(z, d):
        a, b, r = _shell(z)
        q = WALL+d
        lean = .0006*(RIM-z)/RIM
        return [(x, y, z) for x, y in _long(_corners(-a+q, -b+q, a-q, DIV-HALF-lean-d, [r-q, r-q, .0015, .0015], n), n, (14, 6))]

    def back(z, s):
        a, b, r = _shell(z)
        lean = .0006*(RIM-z)/RIM
        x0, x1 = (HALF+lean, a-WALL) if s > 0 else (-a+WALL, -HALF-lean)
        return [(x, y, z) for x, y in _corners(x0, DIV+HALF+lean, x1, b-WALL, [.0015, .0015, r-WALL if s > 0 else .0015, r-WALL if s < 0 else .0015], n)]
    top = RIM+.004
    # A slot-like hollow in the front wall; the wall bulges inwards behind it.
    z0, lean = .0480, degrees(atan2(.0120, RIM-.006))
    y0 = -_shell(z0)[1]
    place = lambda ob: K.move(ob, (0, y0, z0), (lean, 0, 0))
    for loops in ([front(.0085, .0016), front(.0100, 0), front(.0600, 0), front(RIM-LEDGE-.0065, 0), front(RIM-LEDGE-.0025, STEP), front(RIM-LEDGE, STEP)],
                  [front(RIM-LEDGE-.00001, 0), front(RIM-.0006, 0), front(RIM, -.0005), front(top, -.0005)]):
        K.cut(body, K.loft('front', loops, white))
    for s in (1, -1):
        K.cut(body, K.loft('back', [back(.0085, s), back(.0600, s), back(top, s)], white))
    K.join(body, place(K.extrude('bulge', K.rounded_rect((-.0470, -.0110), (.0470, .0110), .0060, 6), .0010, .0058, white, .0012, 2, axes='xzy')))
    K.cut(body, place(K.extrude('slot', K.rounded_rect((-.0430, -.0070), (.0430, .0070), .0050, 6), -.0100, .0034, white, axes='xzy')))
    parts = body
    for x in (-.076, .076):
        for y in (-.044, .044):
            parts = K.join(parts, K.move(K.revolve('foot', [(0, 0), (.0040, 0), (.0048, .0008), (.0052, .0075), (0, .0075)], foot, 20), (x, y, 0)))
    return [parts]


def _long(points, n, parts):
    """Divide the four straight sides of a rounded rectangle (n+1 points a corner) into so many pieces: along x, along y."""
    out = []
    for i in range(4):
        c = points[i*(n+1):(i+1)*(n+1)]
        d = points[(i+1)*(n+1) % len(points)]
        m = parts[0] if i % 2 == 0 else parts[1]
        out += c+[(c[-1][0]+(d[0]-c[-1][0])*k/m, c[-1][1]+(d[1]-c[-1][1])*k/m) for k in range(1, m)]
    return out


PLAY = .0009                                             # between lid and wall, on every side
LID_A, LID_B = .1025-WALL-PLAY-.0004, (.0700-WALL+DIV-HALF)/2-PLAY-.0002


@K.model
def bathroom_clear_lid(thick=.0026, ribs=10, relief=.0005, fin=.0024, high=.0145):
    """The lid: a stiff clear plate, smoky brown, ribbed along its length on top, with an upright grip along its front part. Lies flat at z = 0, front at -y, two round corners there."""
    clear = K.material('bath_lid_clear', (.945, .925, .900), .05, clear=.94)
    outline = lambda d: _corners(-LID_A+d, -LID_B+d, LID_A-d, LID_B-d, [.0240-d, .0240-d, .0022-d, .0022-d], 8)
    plate = K.loft('lid', [[(x, y, z) for x, y in _long(outline(d), 8, (20, 6))] for z, d in ((0, .0004), (.0004, 0),
            (thick-relief-.0002, 0), (thick-relief, .0002))], clear)
    pitch, steps = 2*(LID_B-.0010)/ribs, 6
    # The ribs: rods with a rounded back, shorter where the corners are round.
    for i in range(ribs):
        y0, y1 = -LID_B+.0010+pitch*i, -LID_B+.0010+pitch*(i+1)
        out = max(0., -LID_B+.0240-y0)
        a = LID_A-.0010-(.0240-(max(.0240**2-out**2, 0))**.5 if out else 0.)
        sec = [(y1-.0002, thick-relief-.0004),
               *[(y1-.0002-(y1-y0-.0004)*k/steps, thick-relief+.00005+(relief-.00005)*sin(pi*k/steps)**.6) for k in range(steps+1)],
               (y0+.0002, thick-relief-.0004)]
        m = 10
        K.join(plate, K.loft('rib', [[(-a+2*a*j/m, y, z) for y, z in sec] for j in range(m+1)], clear))
    y, half, z0 = -.0155, .0535, thick-relief-.0004
    rows = [(z0, half), (thick+.0020, half-.0002), (thick+.0060, half-.0012), (thick+.0100, half-.0024),
            (thick+high-.0030, half-.0040), (thick+high-.0008, half-.0062), (thick+high, half-.0072)]
    loops = []
    for i, (z, a) in enumerate(rows):
        t = fin/2-(.0006 if i == len(rows)-1 else 0)
        loops.append([(x, y+v, z) for x, v in _long(_corners(-a, -t, a, t, [.0006]*4, 2), 2, (20, 1))])
    K.join(plate, K.loft('fin', loops, clear))
    return [plate]


def _beech(path):
    """The table's yellow veneer, grain along u."""
    n = 1024
    v = np.linspace(0, 1, n, endpoint=False)[:, None]+.03*T._noise(n, n, (4, 2), 4)
    rings, streak = .5+.5*np.sin(2*np.pi*9*v+5*T._noise(n, n, (3, 1), 3)), T._noise(n, n, (120, 3), 4)
    return T._save(path, T._mix([.820, .610, .290], [.750, .535, .230], np.clip(.25*rings+.6*(streak-.2), 0, 1)))


@K.model
def round_yellow_table(r=.44, ground=GROUND):
    """Round table with a yellow wooden top at z = 0 on three dark legs that stand on a round plate."""
    top = K.material('bath_beech', rough=.38, image=_beech(K.TEX/'bath_beech.jpg'))
    dark = K.material('bath_table_leg', (.055, .065, .085), .45)
    slab = K.revolve('table_top', [(0, -.024), (r-.004, -.024), (r-.001, -.0225), (r, -.019), (r, -.004), (r-.0012, -.0012), (r-.004, 0), (0, 0)], top, 128)
    foot = K.revolve('foot', [(0, ground), (.26, ground), (.26, ground+.010), (.25, ground+.014), (0, ground+.014)], dark, 64)
    for k in range(3):
        a = 2*pi*k/3+.5
        K.join(foot, K.sweep(f'leg_{k}', [(.19*cos(a), .19*sin(a), ground+.010), (.10*cos(a), .10*sin(a), -.0245)],
                             K.rounded_rect((-.022, -.013), (.022, .013), .004, 2), dark, (-sin(a), cos(a), 0)))
    return [K.box_uv(slab, .9), foot]


@K.model
def black_ring_lamp():
    """Black desk lamp: a ring as its foot, a thin leaning pole, a wide flat shade."""
    black = K.material('bath_lamp_black', (.030, .032, .036), .42)
    ring = K.revolve('lamp', [(.058, 0), (.078, 0), (.082, .003), (.082, .013), (.078, .016), (.058, .016), (.054, .013), (.054, .003)], black, 56)
    K.join(ring, K.sweep('pole', [(.068, 0, .012), (.060, 0, .20), (.030, 0, .42)], K.circle(.0045, 10), black, (0, 1, 0)))
    shade = K.revolve('shade', [(.016, .055), (.024, .055), (.110, .002), (.110, 0), (.106, 0), (.022, .050), (.016, .050)], black, 48)
    K.join(ring, K.move(K.revolve('cap', [(0, .044), (.018, .044), (.018, .075), (0, .075)], black, 24), (.026, 0, .372), (0, 14, 0)))
    return [K.join(ring, K.move(shade, (.026, 0, .372), (0, 14, 0)))]


@K.model
def cord_coil():
    """A short black cord wound up, with its plug."""
    black = K.material('bath_cord', (.030, .030, .032), .5)
    path = [((.030+.004*(k % 7)/7)*cos(.7*k), (.017+.003*(k % 5)/5)*sin(.7*k), .0030+.0045*k/24) for k in range(28)]
    coil = K.sweep('cord', [tuple(p) for p in K.smooth(path, 3)][::1], K.circle(.0022, 6), black, (0, 0, 1))
    return [coil, K.box('plug', (-.012, .024, 0), (.012, .052, .016), black, .003, 2)]


# The bathroom corner of the two toothbrushes. Its own frame: x along the long mirror, y towards the wall behind it, z = 0 the stone, the origin at the foot of the splash
# below the joint of the two mirrors. Fitted to thirteen wrist frames (5 to 9 mm).
BEND, SHORT = 40.8, .390                                 # the short mirror turns towards the person by so many degrees; its length
LEFT, FRONT, RIGHT = -.300, -.640, 1.300                 # left wall, front edge of the stone, right wall
SILL, TOP = .1420, 1.165                                 # the glass begins and ends so high over the stone


def _granite(path):
    """Black polished granite with small pale chips."""
    n = 1536
    rgb = T._mix([.090, .098, .102], [.170, .182, .186], T._noise(n, n, (60, 60), 4))
    chip, big = T._noise(n, n, (300, 300), 2), T._noise(n, n, (150, 150), 2)
    rgb = np.where((chip > .80)[..., None], [.40, .41, .40], rgb)
    return T._save(path, np.where((big > .84)[..., None], [.30, .31, .30], rgb))


def _pale_stone(path):
    """Polished stone, nearly white, with soft grey and yellowish clouds."""
    n = 1024
    cloud, vein, warm = T._noise(n, n, (4, 3), 5), T._noise(n, n, (7, 5), 5), T._noise(n, n, (2, 2), 4)
    rgb = T._mix([.70, .71, .69], [.82, .82, .79], np.clip(1.5*cloud-.25, 0, 1))
    rgb = T._mix([.60, .61, .60], rgb, np.clip(np.abs(vein-.5)*10+.78, 0, 1))
    return T._save(path, rgb*T._mix([1., 1., 1.], [1., .985, .90], np.clip(2*warm-.7, 0, 1)))


def _tiles(path, face, joint, rows, cols, wide=.008):
    """Glazed wall tiles with pale joints; one image is a metre."""
    n = 1024
    y, x = np.mgrid[0:n, 0:n]/n
    line = (np.abs((y*rows+.5) % 1-.5)/rows < wide/2) | (np.abs((x*cols+.5) % 1-.5)/cols < wide/2)
    return T._save(path, np.where(line[..., None], joint, T._mix(np.multiply(face, .96), face, T._noise(n, n, (3, 3), 4))))


@K.model
def bath_corner(ground=-.80, h=1.62):
    """Bathroom corner: a stone top, black on the left and pale on the right, with a low splash and an oval basin; over it two mirrors in dark red wood that meet at an angle;
    the white wall on the left with a soap bottle and towels; behind the person a wall with a red door. All fixed. The mirrors really mirror."""
    black = K.material('bath_granite', rough=.10, image=_granite(K.TEX/'bath_granite.jpg'))
    pale = K.material('bath_pale_stone', rough=.10, image=_pale_stone(K.TEX/'bath_pale_stone.jpg'))
    wood, line = K.material('bath_red_wood', (.300, .115, .105), .22), K.material('bath_mirror_line', (.80, .78, .75), .35)
    glass, chrome = K.material('bath_mirror', (.90, .92, .91), 0., 1.), K.material('bath_chrome', (.78, .78, .78), .12, 1.)
    tile = K.material('bath_wall_tile', rough=.14, image=_tiles(K.TEX/'bath_wall_tile.jpg', [.80, .81, .81], [.72, .73, .73], 2, 3, .003))
    band = K.material('bath_black_tile', rough=.12, image=_tiles(K.TEX/'bath_black_tile.jpg', [.045, .050, .055], [.55, .56, .55], 10, 5, .004))
    b, m = np.radians(BEND), .5*np.radians(BEND)
    # the stone: the seam runs 3 degrees askew
    seam = lambda y: .2225+.041*y
    left = K.extrude('black_stone', [(LEFT+.0002, FRONT), (seam(FRONT)-.0002, FRONT), (seam(.02)-.0002, .02),
            (-.02*np.tan(m), .02), (LEFT+.0002, LEFT*np.tan(b)+.02/cos(b))], -.034, 0, black, .0015, 2)
    right = K.extrude('pale_stone', [(seam(FRONT), FRONT), (RIGHT-.0002, FRONT), (RIGHT-.0002, .02), (seam(.02), .02)], -.034, 0, pale, .0015, 2)
    X, Y, A, B = .945, -.355, .205, .158                 # the basin
    K.cut(right, K.extrude('hole', [(X+A*cos(2*pi*k/72), Y+B*sin(2*pi*k/72)) for k in range(72)], -.1, .1, pale))
    K.box_uv(left, .50)
    K.box_uv(right, .80)
    white = K.material('bath_glaze', (.86, .87, .86), .08)
    ring = lambda z, q, d=0.: [(X+(A*q+d)*cos(2*pi*k/72), Y+(B*q+d)*sin(2*pi*k/72), z) for k in range(72)]
    basin = K.loft('basin', [ring(-.150, .30, .012), ring(-.120, .74, .012), ring(-.060, .93, .012), ring(-.0342, 1., .014),
                             ring(-.0342, 1., -.001), ring(-.060, .92), ring(-.110, .74), ring(-.132, .45),
                             ring(-.138, .15)], white)
    parts = [left, right, basin, K.move(K.revolve('drain', [(0, 0), (.022, 0), (.022, .003), (0, .004)], chrome, 32), (X, Y, -.1382))]
    tap = K.join(K.revolve('tap', [(0, .0002), (.025, .0002), (.025, .006), (.020, .012), (.020, .085), (.017, .095), (0, .098)], chrome, 32),
                 K.move(K.box('spout', (-.013, -.125, .050), (.013, 0, .070), chrome, .005, 2), (0, 0, 0)))
    parts.append(K.move(K.join(tap, K.move(K.box('lever', (-.009, -.085, 0), (.009, .012, .010), chrome, .003, 2), (0, 0, .0985), (-8, 0, 0))),
                        (X-.02, -.165, 0)))

    def rail(name, x0, x1, end, y0, y1, z0, z1, mat, turn):
        """A piece along a mirror, from y0 to y1 behind the front of its frame; `end` says which end is mitred at the joint."""
        t = np.tan(m)
        o = [(-y0*t+.0002, y0), (x1, y0), (x1, y1), (-y1*t+.0002, y1)] if end == 'low' else [(x0, y0), (y0*t-.0002, y0), (y1*t-.0002, y1), (x0, y1)]
        p = K.extrude(name, o, z0, z1, mat, .0012 if mat is wood else 0, 2)
        return K.move(p, (0, 0, 0), (0, 0, turn))
    for k, (x0, x1, end, turn) in enumerate(((0, RIGHT-.0002, 'low', 0.), (-SHORT, 0, 'high', BEND))):
        r = lambda name, *a: rail(f'{name}_{k}', x0, x1, end, *a, turn)
        if k:
            parts.append(K.box_uv(r('splash', .003, .019, .0002, .0998, black), .5))
        else:                                            # black as far as the seam, pale beyond
            parts += [K.box_uv(K.extrude('splash_a', [(-.0012, .003), (.2222, .003), (.2222, .019), (-.0070, .019)], .0002, .0998, black), .5),
                      K.box_uv(K.box('splash_b', (.2224, .003, .0002), (x1, .019, .0998), pale), .8)]
        parts += [r('line_low', .001, .034, .1000, .1055, line), r('rail_a', .000, .034, .1057, .1170, wood),
                  r('rail_b', .006, .034, .1172, .1290, wood), r('rail_c', .003, .034, .1292, .1385, wood),
                  r('line_high', .010, .034, .1387, SILL-.0002, line), r('mirror', .0280, .0340, SILL, TOP, glass)]
    side = [K.box('stile_a', (-SHORT, 0, .1057), (-SHORT+.012, .034, TOP), wood, .0012, 2),
            K.box('stile_b', (-SHORT+.0122, .006, SILL), (-SHORT+.024, .0278, TOP), wood, .0012, 2),
            K.box('stile_line', (-SHORT+.0242, .012, SILL), (-SHORT+.028, .0278, TOP), line)]
    parts += [K.move(p, (0, 0, 0), (0, 0, BEND)) for p in side]+[K.box('joint', (-.0045, .0150, SILL), (.0045, .0272, TOP), line),
            K.box('stile_right', (RIGHT-.030, 0, SILL), (RIGHT-.0004, .0278, TOP), wood, .0012, 2)]
    # dark red box over the mirrors with small lamps
    parts.append(K.extrude('over',
                           [(LEFT+.0002, -.52), (-.10, -.27), (RIGHT-.0002, -.27), (RIGHT-.0002, .034), (-.013, .034), (LEFT+.0002, -.215)],
                           TOP+.0002, TOP+.21, wood))
    lamp, sky = K.material('bath_spot', (1., .97, .92), .5, emit=22.), K.material('bath_ceiling_lamp', (.97, .98, 1.), .5, emit=9.)
    parts += [K.move(K.revolve(f'spot_{i}', [(0, -.004), (.030, -.004), (.030, 0), (0, 0)], lamp, 20), (x, -.12, TOP)) for i, x in enumerate((.10, .55, 1.0))]
    # walls: white tiles over a black band
    G, X1, Y0, plain = ground, 1.95, -2.05, K.material('bath_ceiling', (.80, .81, .81), .8)
    parts += [K.box_uv(K.box('wall_left', (LEFT-.10, Y0, .0952), (LEFT, .30, h), tile), 1.),
              K.box_uv(K.box('band_left', (LEFT-.10, Y0, G), (LEFT-.0002, .30, .0950), band), 1.),
              K.box_uv(K.box('wall_mirror', (LEFT+.0002, .0345, G), (X1, .13, h), tile), 1.),
              K.box_uv(K.box('wall_right', (RIGHT, -.70, G), (RIGHT+.10, .0343, h), tile), 1.),
              K.box_uv(K.box('wall_far', (X1, Y0, G), (X1+.1, .13, h), tile), 1.),
              K.box_uv(K.box('wall_back', (LEFT+.0002, Y0-.10, .0952), (1.045, Y0, h), tile), 1.),
              K.box_uv(K.box('band_back', (LEFT+.0002, Y0-.10, G), (1.045, Y0-.0002, .0950), band), 1.),
              K.box('ceiling', (LEFT-.10, Y0-.10, h+.0002), (X1+.1, .13, h+.08), plain),
              K.box_uv(K.box('floor', (LEFT-.10, Y0-.10, G-.08), (X1+.1, .13, G-.0002), band), 1.),
              K.box('ceiling_lamp', (.25, -1.45, h-.02), (.85, -.85, h-.0002), sky)]
    red, steel = K.material('bath_red_door', (.27, .040, .050), .30), K.material('bath_steel', (.70, .70, .70), .25, 1.)
    parts += [K.box('door', (1.0452, Y0-.08, G), (1.88, Y0-.01, 1.30), red, .002, 1),
              K.box_uv(K.box('wall_door', (1.8802, Y0-.10, G), (X1-.0002, Y0, h), tile), 1.),
              K.box_uv(K.box('wall_over', (1.0452, Y0-.10, 1.3002), (1.88, Y0, h), tile), 1.),
              K.move(K.revolve('knob', [(0, 0), (.012, 0), (.012, .030), (.026, .040), (.026, .058), (0, .066)], steel, 24),
                     (1.13, Y0-.0098, .18), (90, 0, 0)),
              K.sweep('rail', [(.02, Y0+.045, -.16), (.40, Y0+.045, .02)], K.circle(.011, 12), steel, (0, 1, 0))]
    # under the stone
    dark = K.material('bath_front', (.060, .055, .055), .35)
    parts += [K.box('front', (LEFT+.0002, FRONT+.03, G+.10), (RIGHT-.0002, FRONT+.05, -.0345), dark, .001, 1),
              K.box('plinth', (LEFT+.0002, FRONT+.09, G), (RIGHT-.0002, FRONT+.11, G+.0998), dark)]
    # on the left wall: soap bottle in its holder, towels on a ring
    white, ink = K.material('bath_bottle', (.86, .86, .84), .30), K.material('bath_pump', (.030, .030, .032), .30)
    bottle = K.revolve('soap_bottle', [(0, 0), (.0255, 0), (.0275, .002), (.0275, .108), (.022, .116), (0, .117)], white, 36)
    K.paint(bottle, ink, lambda c, n: c.z < .009 or c.z > .1085)
    K.join(bottle, K.revolve('pump',
                             [(0, .1172), (.0145, .1172), (.0145, .130), (.0050, .131), (.0050, .146), (.0095, .1465), (.0095, .155), (0, .156)],
                             ink, 24))
    K.join(bottle, K.box('nozzle', (-.0062, -.034, .1468), (.0062, 0, .1545), ink, .002, 2))
    parts += [K.move(bottle, (-.2565, -.369, .3367), (0, 0, 55)),
              K.box('holder', (LEFT+.0002, -.392, .3240), (-.2300, -.346, .3364), ink, .002, 1),
              K.box('holder_back', (LEFT+.0002, -.392, .3366), (LEFT+.010, -.346, .400), ink, .002, 1)]
    cloth = K.material('bath_towel', (.80, .81, .80), .95)
    parts.append(K.sweep('towel_bar', [(LEFT+.0002, -.60, .86), (LEFT+.055, -.60, .86), (LEFT+.056, -.601, .86),
            (LEFT+.056, -.899, .86), (LEFT+.055, -.90, .86), (LEFT+.0002, -.90, .86)], K.circle(.006, 12), chrome, (0, 0,
            1)))
    for i, (a, c, z) in enumerate(((-.745, -.625, .54), (-.870, -.755, .50))):
        parts.append(K.extrude(f'towel_{i}', [(LEFT+.044, z), (LEFT+.049, z), (LEFT+.049, .8672), (LEFT+.063, .8672),
                (LEFT+.063, z), (LEFT+.071, z), (LEFT+.071, .873), (LEFT+.067, .877), (LEFT+.046, .877), (LEFT+.041, .873),
                (LEFT+.041, z)], a, c, cloth, .001, 1, 'xzy'))
    return K.cut_up(parts)


@K.model
def clear_glass(r=.0428, height=.0950, wall=.0026, floor=.0165, flutes=24):
    """Straight clear tumbler, fluted inside, on z = 0. Its heavy bottom is pressed in waves and rings above and below, which catch the light."""
    clear, n = K.material('bath_glass_clear', (.95, .96, .955), .03, clear=.972), 120
    loop = lambda q, z, wave=0., lift=0., k0=12: [((q+wave*cos(flutes*t))*cos(t), (q+wave*cos(flutes*t))*sin(t),
            z+lift*(.5+.5*cos(k0*t+90*q))) for t in np.linspace(0, 2*pi, n, endpoint=False)]
    out = [(.0040, .0020), (.0090, .0052, 0, .0010, 6), (.0140, .0016, 0, .0006, 6), (.0200, .0062, 0, .0018),
           (.0260, .0014, 0, .0008), (.0310, .0050, 0, .0014), (.0350, .0010), (r-.0050, 0), (r-.0022, .0004),
           (r-.0006, .0022), (r, .0050), (r-.0006, .0090, .0004),
           (r-.0006, .0190, .0004), (r, .0240), (r, .0620), (r, height-.0018), (r-.0005, height-.0005)]
    inn = [(r-wall/2, height), (r-wall+.0005, height-.0005), (r-wall, height-.0018), (r-wall, height-.0120, .0001),
           (r-wall-.0005, .0620, .0005), (r-wall-.0008, .0340, .0007), (r-wall-.0018, floor+.0070, .0006),
           (r-wall-.0050, floor+.0018, .0004), (.0300, floor-.0010, 0, .0024), (.0240, floor+.0012, 0, .0030),
           (.0180, floor-.0022, 0, .0024), (.0120, floor+.0014, 0, .0012, 6), (.0060, floor-.0008, 0, .0004, 6),
           (.0030, floor)]
    glass = K.loft('glass', [loop(*p) for p in out]+[loop(*p) for p in inn], clear)
    K.paint(glass, K.material('bath_glass_cut', (.92, .94, .93), .05, clear=.86), lambda c, nrm: c.z < .0225)
    return [glass]


@K.model
def white_brush(length=.195):
    """White hotel toothbrush along x: the head at +x, the butt at -x, tufts down (-z). z = 0 lies in the middle of the handle."""
    white, tuft = K.material('bath_brush_white', (.88, .87, .78), .30), K.material('bath_brush_tufts', (.90, .89, .82), .75)
    s = length/.195
    #  from the butt: along, half width, half thickness, height of the middle
    keys = [(0, .0014, .0012, 0), (.0020, .0036, .0024, 0), (.0100, .0052, .0033, 0), (.0300, .0060, .0037, 0),
            (.0500, .0058, .0040, .0003), (.0700, .0051, .0041, .0010), (.0820, .0046, .0041, .0018),
            (.0920, .0048, .0041, .0026), (.1000, .0049, .0040, .0034),
            (.1130, .0037, .0033, .0046), (.1300, .0024, .0025, .0060), (.1480, .0023, .0023, .0074),
            (.1570, .0036, .0023, .0080), (.1660, .0062, .0023, .0084), (.1760, .0070, .0023, .0086),
            (.1860, .0062, .0022, .0087), (.1920, .0042, .0019, .0087), (.1950, .0012, .0010, .0087)]
    loops = [[(s*x-length/2, y, z+c) for y, z in K.oval(0, 0, w, t, t, 2.5, 24)] for x, w, t, c in K.smooth(keys, 4)]
    brush = K.loft('brush', loops, white)
    # the tufts: rows across the head on one block, open between their tips
    x0, pitch, rows = .1605, .0036, 8
    for i in range(rows):
        x = x0+pitch*i
        w = float(np.interp(x+.0013, [.1570, .1660, .1760, .1860, .1920], [.0030, .0050, .0057, .0050, .0032]))
        K.join(brush, K.box(f'tuft_{i}', (s*x-length/2, -w, -.0030+(.0008 if i % 2 else 0)), (s*x-length/2+.0027, w, .0076), tuft, .0004, 1))
    return [brush]


@K.model
def white_paper_cup():
    """White cup upside down with a wrinkled, wider hem on the stone. Its inside is never seen: it is closed here."""
    white, n = K.material('bath_cup_white', (.86, .85, .79), .45), 72
    hem = lambda q, z, a: [((q+a*sin(5*t)+.6*a*sin(9*t+1))*cos(t), (q+a*sin(5*t)+.6*a*sin(9*t+1))*sin(t), z) for t in np.linspace(0, 2*pi, n, endpoint=False)]
    return [K.loft('cup', [hem(.0470, 0, .0016), hem(.0490, .0012, .0018), hem(.0455, .0140, .0010),
                           hem(.0410, .0320, .0004), hem(.0370, .0600, 0), hem(.0328, .0960, 0), hem(.0318, .0985, 0),
                           hem(.0300, .0992, 0), hem(.0280, .0965, 0)], white)]


@K.model
def small_soap():
    """Small pale yellow soap, long along x."""
    return [K.extrude('soap', K.rounded_rect((-.0280, -.0175), (.0280, .0175), .009, 7), 0, .0200,
                      K.material('bath_soap_yellow', (.86, .84, .56), .40), .007, 5)]


@K.model
def small_white_box():
    """Small white box, long along x."""
    return [K.box('box', (-.029, -.020, 0), (.029, .020, .030), K.material('bath_box_white', (.85, .85, .82), .5), .003, 2)]


def _folds(heap, times, deep):
    """Closer and deeper folds than a heap of clothes has."""
    heap.waves, plain = [(f*times, p, k) for f, p, k in heap.waves], heap.height
    heap.height = lambda x, y: plain(x, y)*(1-deep+deep*abs(sin(2.1*heap.waves[0][0][0]*x+2.1*heap.waves[1][0][1]*y+1.)))
    return heap


@K.model
def towel_stack():
    """White box, on it a folded brown towel with a loop at its corner, on that a purple one thrown down. Long along x, front at -y; the origin under the middle of the box."""
    from models.lab_tableware import Heap
    white, brown = K.material('bath_box_white', (.85, .85, .82), .5), K.material('bath_brown_towel', (.42, .20, .175), .95)
    violet = K.material('bath_violet_towel', (.56, .20, .60), .95)
    parts = [K.box('box', (-.112, -.095, 0), (.112, .095, .0200), white, .0015, 2)]
    fold = [(-.090, .0205), (.060, .0205), (.084, .0215), (.094, .0290), (.094, .0350), (.084, .0425), (.060, .0440),
            (-.088, .0400), (-.090, .0380), (-.090, .0312), (.070, .0330), (.076, .0322), (.070, .0312), (-.090, .0290)]
    parts.append(K.extrude('brown', fold, -.108, .070, brown, .002, 2, 'xzy'))
    loop = K.smooth([(-.088, -.100, .0345), (-.105, -.106, .0330), (-.122, -.103, .0310), (-.126, -.096, .0300),
                     (-.118, -.091, .0305), (-.102, -.092, .0325), (-.088, -.094, .0345)], 5)
    parts.append(K.sweep('loop', loop, K.circle(.0018, 8), brown, (0, 0, 1)))
    heap = Heap([(-.125, -.010), (-.085, -.070), (-.010, -.088), (.050, -.050), (.098, -.030), (.090, .050), (.030, .092), (-.050, .080), (-.105, .040)],
                (-.012, .005), .056, 8, 5)
    return parts+[K.move(_folds(heap, 2.5, .32).mesh('violet', violet), (0, 0, .0446))]


@K.model
def two_cloths():
    """A pink cloth in points on a folded blue one, against the wall at -x."""
    from models.lab_tableware import Heap
    pink, blue = K.material('bath_pink_cloth', (.90, .28, .42), .95), K.material('bath_blue_cloth', (.13, .17, .62), .95)
    low = K.extrude('blue', K.rounded_rect((-.062, -.070), (.066, .070), .014, 5), 0, .0140, blue, .005, 3)
    top = Heap([(-.060, -.055), (-.010, -.078), (.030, -.060), (.062, -.066), (.050, -.010), (.058, .050), (.010, .048), (-.020, .070), (-.062, .055)],
               (-.004, 0), .042, 5, 6)
    return [low, K.move(_folds(top, 3.5, .4).mesh('pink', pink), (0, 0, .0143))]
