"""An office with a white table before a glass writing board, DROID's TRI recordings of 1 and 2 November 2023: grey bowls in a stack, a red bowl, a pine cupboard on the table, a laundry basket beside it.

Everything is in the frame of the arm's base: the table stands parallel to it. Both room cameras (called FINE) see the table's edges within 1 cm of each other, the wall edge within 5 mm; height of the table from a bean on it that the wrist camera
passes twice. The board, the cupboard and the cameras on their arms: 1 to 3 cm. What stands farther away was seen by one camera only: 5 to 20 cm."""
from math import pi

import bmesh
import numpy as np

from models import kit as K, textures as T

TOP, GROUND = -.0216, -.760
X0, X1, Y0, Y1 = .275, 1.224, -.265, 1.185                 # the table
WALL, FAR, NEAR = 1.275, -4.10, 2.55                       # the board's wall, the walls to the right and to the left of the arm


def _pine(path, seed=4, n=1400):
    """Glued pine boards, 1 m by 1 m, their grain upright, with a few dark knots."""
    r = np.random.default_rng(seed)
    y, x = (np.mgrid[0:n, 0:n]+.5)/n
    knots = [(r.random(), r.random(), r.uniform(.004, .009), r.uniform(1.4, 2.6)) for _ in range(15)]
    bend = .010*(T._noise(n, n, (3, 5), 3)-.5)
    d = np.zeros((n, n))
    for a, b, w, l in knots:                                # the grain runs round a knot
        u, v = (x-a)/(3*w), (y-b)/(5*w*l)
        d += w*1.6*np.tanh(2*u)*np.exp(-u*u-v*v)
    q = x+bend-d
    edge = np.sort(np.r_[0., np.cumsum(r.uniform(.075, .15, 14))])
    board = np.searchsorted(edge, x)
    tone, off = r.random(20)[board], r.random(20)[board]
    ring = .5+.5*np.sin(2*pi*(q*46+off*7+2.2*T._noise(n, n, (2, 9), 6)))
    fine = T._noise(n, n, (7, 330), 3)
    t = np.clip(.42*ring**2+.30*tone+.35*(fine-.3), 0, 1)
    a = T._mix([.82, .675, .455], [.60, .425, .225], t)
    for a0, b0, w, l in knots:
        s = np.sqrt(((x-a0)/w)**2+((y-b0)/(w*l))**2)
        k = np.clip(1.25-s, 0, 1)[..., None]
        a = a*(1-k)+np.array([.20, .13, .07])*k
    return T._save(path, a)


def pine():
    return K.material('pine_boards', rough=.45, image=_pine(K.TEX/'pine_boards.jpg'))


def _upright(name, lo, hi, mat, r=.002):
    """A block of pine; its grain is upright on every side."""
    ob = K.box(name, lo, hi, mat, r, 1)
    return K.box_uv(ob, 1.)


@K.model
def white_office_table(bean=True):
    """White table with rounded corners on four legs, and the bean that lies on it."""
    white, steel = K.material('office_top', (.845, .845, .825), .38), K.material('office_leg', (.55, .55, .56), .4, .5)
    parts = [K.extrude('top', K.rounded_rect((X0, Y0), (X1, Y1), .058, 10), TOP-.026, TOP, white, .003, 2)]
    parts += [K.box(f'leg_{i}', (x-.025, y-.025, GROUND+.0002), (x+.025, y+.025, TOP-.0262), steel, .003,
                    1) for i, (x, y) in enumerate(((X0+.09, Y0+.09), (X1-.09, Y0+.09), (X0+.09, Y1-.09), (X1-.09, Y1-.09)))]
    if not bean:
        return parts
    bean = K.revolve('bean', [(0, 0), (.0035, .0002), (.0052, .0016), (.0040, .0030), (0, .0036)], K.material('office_bean', (.70, .66, .16), .6), 20)
    bean.data.transform(__import__('mathutils').Matrix.Diagonal((1.35, .62, 1, 1)))
    return parts+[K.move(bean, (.7335, .267, TOP+.0001), (0, 0, 62))]


@K.model
def pine_cupboard():
    """Pine cupboard with two doors, on four small feet."""
    wood, dark, steel = pine(), K.material('pine_gap', (.22, .14, .08), .8), K.material('pine_grip', (.55, .55, .56), .3, .8)
    x0, x1, y0, y1, z0, z1, mid = .8775, 1.186, .428, 1.170, TOP+.004, .822, .852
    parts = [_upright('body', (x0+.021, y0, z0), (x1, y1, z1), wood), K.box('gap', (x0+.0195, y0+.004, z0+.004), (x0+.0208, y1-.004, z1-.004), dark),
             _upright('door_a', (x0, y0, z0), (x0+.0193, mid-.0015, z1), wood), _upright('door_b', (x0, mid+.0015, z0), (x0+.0193, y1, z1), wood)]
    parts += [K.box(f'grip_{i}', (x0-.024, y-.005, .255), (x0-.014, y+.005, .510), steel, .002, 1) for i, y in enumerate((mid-.022, mid+.022))]
    parts += [K.box(f'grip_foot_{i}_{k}', (x0-.0138, y-.004, z-.004), (x0-.0002, y+.004, z+.004),
                    steel) for i, y in enumerate((mid-.022, mid+.022)) for k, z in enumerate((.275, .490))]
    return parts+[K.box(f'foot_{i}', (x-.012, y-.012, TOP+.0001), (x+.012, y+.012, z0-.0001), K.material('pine_foot',
            (.05, .05, .05), .7)) for i, (x, y) in enumerate(((x0+.06, y0+.04), (x1-.05, y0+.04), (x0+.06, y1-.04),
            (x1-.05, y1-.04)))]


def _camera(name, lens, look, right, ends):
    """A stereo camera on a tripod head, its left lens at `lens`; `ends` are the turns of the black profile that carries it."""
    black, steel = K.material('board_black', (.045, .045, .05), .45), K.material('board_steel', (.62, .62, .62), .3, .8)
    box = K.box(name, (-.0875, -.0165, -.0150), (.0875, .0165, .0150), black, .012, 4)
    m = np.array(lens)+.060*np.array(right)-.0300*np.array(look)
    a = np.degrees(np.arctan2(look[1], look[0]))-90
    K.move(box, m, (0, 0, a))
    post = [K.move(K.revolve(name+'_head', [(0, -.050), (.013, -.050), (.017, -.035), (.013, -.019), (0, -.019)], black, 20), m),
            K.move(K.revolve(name+'_pin', [(0, -.085), (.007, -.085), (.007, -.0502), (0, -.0502)], steel, 16), m)]
    z = m[2]-.0852
    p, q, s = np.r_[m[:2], z-.015], np.r_[ends[0], z-.015], np.r_[ends[1], z-.015]
    bar = K.sweep(name+'_bar', [p+(p-q)/np.linalg.norm(p-q)*.02, q], [(.0148, .013), (-.0148, .013), (-.0148, -.013), (.0148, -.013)], black, up=(0, 0, 1))
    return [box, *post, bar, K.box(name+'_post', (s[0]-.02, s[1]-.02, GROUND+.0003), (s[0]+.02, s[1]+.02, z), black)]


@K.model
def board_office(day=2.2, light=2.0, cams=True):
    """The office: a glass writing board on the wall behind the table, white furniture and a screen to the right, a desk to the left, dark carpet, and DROID's two room cameras on their arms."""
    g, h = GROUND, 2.02
    paint, trim = K.material('board_paint', (.70, .69, .665), .9), K.material('board_trim', (.80, .80, .79), .5)
    black, white = K.material('board_black', (.045, .045, .05), .45), K.material('board_white', (.80, .80, .78), .45)
    carpet, steel = K.material('board_carpet', (.115, .115, .120), .97), K.material('board_steel', (.62, .62, .62), .3, .8)
    grey = K.material('board_chair', (.36, .36, .36), .9)
    x0, x1, wood = -2.6, WALL, pine()
    B = lambda n, lo, hi, m, r=0., s=1: K.box(n, lo, hi, m, r, s)
    parts = [B('floor', (x0-.1, FAR-.1, g-.05), (x1+.1, NEAR+.1, g), carpet),
             B('ceiling', (x0-.1, FAR-.1, h), (x1+.1, NEAR+.1, h+.05), K.material('board_ceiling', (.80, .80, .78), .9))]
    parts += [B(f'lamp_{i}', (-1.0, y-.30, h-.012), (.2, y+.30, h-.0004),
                K.material('board_lamp', (1., .985, .95), .5, emit=light*4)) for i, y in enumerate((-2.2, .3))]
    # Board wall: glass on four steel studs, 2 cm before the wall.
    parts += [B('wall_board', (x1, FAR, g+.0002), (x1+.1, NEAR, h-.0002), paint),
              B('skirt_board', (x1-.012, FAR+.0004, g+.0002), (x1-.0002, NEAR-.0004, g+.10), black)]
    parts += [B('glass', (x1-.031, -1.78, .135), (x1-.023, .93, 1.42), K.material('board_glass', (.58, .685, .685), .32), .001, 1),
              B('glass_back', (x1-.0226, -1.77, .145), (x1-.0002, .92, 1.41), K.material('board_glass_back', (.45, .53, .53), .6))]
    parts += [K.move(K.revolve(f'stud_{i}_{k}', [(0, 0), (.0115, 0), (.0115, .010), (.009, .013), (0, .013)], steel, 24),
                     (x1-.0312, y, z),
                     (0, -90, 0)) for i, y in enumerate((-1.68, -.70, -.014, .83)) for k, z in enumerate((.195, 1.36))]
    # Wall to the right: a column in the corner, a window beyond it.
    parts += [B('wall_right', (.0, FAR-.1, g+.0002), (x1+.1, FAR, h-.0002), paint),
              B('wall_right_low', (x0-.1, FAR-.1, g+.0002), (-.0002, FAR, .95), paint),
              B('window', (x0-.1, FAR-.06, .9502), (-.0502, FAR-.05, h-.0002), K.material('board_day', (.62, .70, .84), .5, emit=day)),
              B('window_side', (-.05, FAR-.05, .9502), (-.0002, FAR+.012, h-.0002), trim),
              B('window_sill', (x0, FAR+.0002, .925), (.0, FAR+.03, .9500), trim),
              B('corner', (.70, FAR+.0002, g+.0002), (x1-.0002, FAR+.06, h-.0002), trim),
              B('skirt_right', (x0, FAR+.0002, g+.0002), (.6998, FAR+.012, g+.10), black)]
    # Wall to the left: white as far as a post, then a partition of dark glass.
    parts += [B('wall_left', (-.42, NEAR, g+.0002), (x1+.1, NEAR+.1, h-.0002), paint),
              B('skirt_left', (-.42, NEAR-.012, g+.0002), (x1-.0124, NEAR-.0002, g+.10), black),
              B('post_left', (-.50, NEAR-.02, g+.0002), (-.4204, NEAR+.1, h-.0002), trim),
              B('partition', (x0-.1, NEAR+.04, g+.0002), (-.5002, NEAR+.05, h-.0002), K.material('board_partition', (.27, .30, .34), .25))]
    parts += [B(f'blind_{i}', (x0, NEAR+.030, z), (-.5004, NEAR+.0398, z+.012), black) for i, z in enumerate(np.arange(.75, 1.9, .16))]
    parts += [B('wall_back', (x0-.1, FAR, g+.0002), (x0, NEAR, h-.0002), paint)]
    # Below and beside the table: pine board against the wall, low bench with a book, chest of drawers with a chessboard.
    parts += [_upright('pine_low', (WALL-.045, -.505, g+.0002), (WALL-.0125, -.205, -.012), wood)]
    parts += [B('bench', (.755, -1.660, -.385), (1.245, -1.340, -.155), white, .003, 1),
              B('bench_gap', (.7535, -1.640, -.375), (.7548, -1.360, -.180), K.material('board_pink', (.80, .36, .47), .7))]
    parts += [B(f'bench_leg_{i}', (x, y, g+.0002), (x+.03, y+.03, -.3852),
                white) for i, (x, y) in enumerate(((.76, -1.655), (1.21, -1.655), (.76, -1.375), (1.21, -1.375)))]
    brown = K.material('board_book', (.30, .215, .19), .7)
    parts += [K.move(B('book', (-.105, -.070, .0002), (.105, .070, .026), brown, .003, 1), (.935, -1.500, -.155), (0, 0, 62))]
    parts += [B('chest', (.765, -2.060, g+.03), (1.245, -1.664, .135), white, .003, 1),
              B('chest_top', (.750, -2.070, .1352), (1.250, -1.662, .158), white, .004, 1)]
    for i, z in enumerate(np.arange(g+.07, .10, .115)):
        parts += [B(f'drawer_{i}', (.752, -2.035, z), (.7648, -1.690, z+.103), trim, .003, 1),
                  B(f'drawer_grip_{i}', (.734, -1.905, z+.050), (.7518, -1.820, z+.062), steel, .003, 1)]
    parts += [K.fit_uv(K.move(B('chess', (-.150, -.105, .0002), (.150, .105, .006),
                                K.material('board_chess', rough=.5, image=_chess(K.TEX/'board_chess.png'))), (0, 0,
                                0)), (-.150, -.105), (.150, .105))]
    K.move(parts[-1], (.965, -1.860, .158), (0, 0, 78))
    # A white tube cart with a rack, a vase on it.
    tube = [(.0105*u, .0105*w) for u, w in K.circle(1., 12)]
    a, b, y0, y1, z = .62, 1.19, -3.10, -2.30, .185
    frame = [K.sweep('cart_front',
                     K.smooth([(a, y0, g+.02), (a, y0, z-.05), (a, y0, z), (a, y0+.05, z), (a, y1-.05, z), (a, y1, z), (a, y1, z-.05), (a, y1, g+.02)], 4),
                     tube, white, up=(1, 0, 0)), K.sweep('cart_back', [(b, y0, g+.02), (b, y0, .655)], tube,
                     white), K.sweep('cart_back_b', [(b, y1, g+.02), (b, y1, .655)], tube, white)]
    parts += frame+[B(f'cart_rail_{i}', (b-.008, y0+.0112, q), (b+.008, y1-.0112, q+w),
                      white) for i, (q, w) in enumerate(((.625, .03), (.53, .012), (.44, .03), (.33, .012), (.24, .03)))]+[B('cart_mesh',
                      (b+.0084, y0+.0112, .16), (b+.012, y1-.0112, .64), K.material('board_mesh', (.70, .71, .69), .8))]
    parts += [B('cart_shelf', (a+.0112, y0+.012, .135), (b-.0112, y1-.012, .165), K.material('board_shelf', (.42, .33, .25), .6)),
              B('cart_low', (a+.0112, y0+.012, -.52), (b-.0112, y1-.012, -.49), white)]
    parts += [K.move(K.revolve('vase', [(0, .0004), (.038, .0004), (.052, .035), (.046, .080), (.040, .080), (0, .070)],
                               K.material('board_vase', (.36, .30, .22), .6), 28), (.98, -2.62,
                               .165)), K.move(K.revolve('flowers',
                               [(0, .0806), (.050, .085), (.072, .115), (.050, .150), (0, .160)],
                               K.material('board_flower', (.72, .56, .47), .9), 14), (.98, -2.62, .165))]
    # White cabinets with a black top, a big dark screen on it, a grey office chair before them.
    parts += [B('cabinet', (-1.40, -3.62, g+.05), (.455, -3.072, -.031), white, .003, 1),
              B('cabinet_top', (-1.42, -3.64, -.0308), (.470, -3.040, .004), black, .003, 1),
              B('cabinet_foot', (-1.39, -3.60, g+.0002), (.445, -3.10, g+.0498), black)]
    for i, x in enumerate((-1.395, -.470)):
        for k, (q, w) in enumerate(((g+.055, .345), (g+.405, .315))):
            parts += [B(f'front_{i}_{k}', (x+.004, -3.0718, q), (x+.920, -3.052, q+w), white, .003, 1),
                      B(f'front_grip_{i}_{k}', (x+.38, -3.0518, q+w-.055), (x+.55, -3.030, q+w-.043), steel, .003, 1)]
    parts += [B('screen', (-1.15, -3.42, .10), (.235, -3.36, .90), K.material('board_screen', (.018, .018, .022), .18), .006, 2),
              B('screen_foot', (-.80, -3.52, .0042), (.05, -3.30, .0998), black, .004, 1)]
    c = (-.52, -2.10)
    parts += [K.move(B('chair_seat', (-.245, -.235, 0), (.245, .235, .075), grey, .030, 3), (*c, -.30)),
              K.move(B('chair_back', (-.215, -.030, 0), (.215, .030, .42), grey, .028, 3), (c[0]-.05, c[1]-.24, -.13), (0, 0, 8)),
              K.move(K.revolve('chair_post', [(0, 0), (.025, 0), (.025, .35), (0, .35)], black, 20), (*c, -.6605))]
    parts += [K.move(K.sweep(f'chair_foot_{i}', [(.03, 0, .085), (.30, 0, .060)],
                             [(.012, .02), (-.012, .02), (-.012, -.02), (.012, -.02)], steel, up=(0, 0, 1)), (*c, g), (0, 0,
                             72*i+15)) for i in range(5)]
    parts += [K.move(K.revolve('chair_ring', [(.205, -.008), (.221, -.008), (.221, .008), (.205, .008)], steel, 40), (*c, g+.24))]
    # Black desk on two columns by the left wall, small things on it.
    z = .050
    parts += [B('desk', (.415, 1.44, z-.028), (1.215, 2.46, z), black, .003, 1),
              B('desk_leg', (.62, 1.90, g+.045), (.70, 1.98, z-.0282), black),
              B('desk_leg_b', (.93, 1.90, g+.045), (1.01, 1.98, z-.0282), black),
              B('desk_foot', (.60, 1.60, g+.0002), (.72, 2.30, g+.0448), black),
              B('desk_foot_b', (.91, 1.60, g+.0002), (1.03, 2.30, g+.0448), black)]
    parts += [K.move(K.revolve('tumbler', [(0, .0004), (.034, .0004), (.040, .02), (.041, .150), (0, .156)],
                               K.material('board_tumbler', (.72, .72, .73), .4), 28), (.86, 1.93,
                               z)), K.move(K.revolve('tumbler_lid', [(0, .1565), (.030, .1565), (.030, .185), (0, .185)],
                               black, 24), (.86, 1.93, z))]
    for i, (x, y, s, c) in enumerate(((.62, 1.74, .035, (.75, .10, .08)), (.71, 1.80, .028, (.12, .20, .50)),
            (.76, 1.72, .030, (.80, .66, .10)), (.67, 1.62, .025, (.70, .12, .10)), (.52, 1.60, .030, (.75, .12, .08)))):
        parts.append(K.move(B(f'toy_{i}', (-s, -.6*s, .0002), (s, .6*s, .9*s), K.material(f'board_toy_{i}', c, .5), .003, 1), (x, y, z), (0, 0, 37*i)))
    parts += [K.move(K.revolve('saucer', [(0, .0002), (.040, .0002), (.046, .008), (0, .006)], white, 28), (.50, 1.84, z))]
    # The two room cameras.
    if not cams:
        return parts
    parts += _camera('camera_left', (.193, .507, .388), (.6439, -.7429, -.1828), (-.756, -.654, -.004),
                     ((-.10, .43), (-.12, .43)))+_camera('camera_right', (.159, -.487, .434), (.4457, .8934, -.0565),
                     (.895, -.446, .0), ((-.10, -.43), (-.12, -.43)))
    return parts


def _chess(path, nx=14, ny=10, s=40):
    y, x = np.mgrid[0:ny*s, 0:nx*s]
    a = np.where(((x//s+y//s) % 2 == 0) & (x >= s//2) & (x < nx*s-s//2) & (y >= s//2) & (y < ny*s-s//2), .05, .85)
    return T._save(path, np.repeat(a[..., None], 3, 2))


def _around(points, n):
    """n points at equal steps along a smooth closed line through `points`, and the directions outward."""
    p = np.array(K.smooth(points, 24, closed=True))[:, :2]
    q = np.r_[p, p[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    at = np.arange(n)/n*s[-1]
    r = np.c_[np.interp(at, s, q[:, 0]), np.interp(at, s, q[:, 1])]
    t = np.roll(r, -1, 0)-np.roll(r, 1, 0)
    o = np.c_[t[:, 1], -t[:, 0]]/np.linalg.norm(t, axis=1)[:, None]
    return r, o*np.sign(((r-r.mean(0))*o).sum(1).mean())


@K.model
def hip_basket(rim=.010, high=.321, n=56, rows=7, wall=.0025):
    """White laundry basket, curved to sit on the hip: square holes, a wide rolled rim, grey grips at the four sides. On a dark stool; a red tub behind it."""
    white, grey = K.material('hip_white', (.90, .90, .92), .35), K.material('hip_grip', (.36, .37, .39), .6)
    line = [(.300, -.279), (.480, -.290), (.660, -.324), (.850, -.370), (.950, -.440), (.965, -.560), (.915, -.665),
            (.780, -.712), (.560, -.708), (.380, -.655), (.280, -.545), (.258, -.390)]
    p, out = _around(line, n)
    mid, foot = p.mean(0), rim-high
    lip = rim-.030
    levels = [(foot, 0.)]+[(foot+.022+(lip-.012-foot-.022)*k/rows, 0.) for k in range(rows+1)]+[(lip, 0.), (lip+.001, .015), (rim-.008, .019), (rim, .010)]
    bm = bmesh.new()

    def level(z, o, w):
        f = 1-.16*(rim-z)/high
        return [bm.verts.new((*(mid+(q-mid)*f+u*(o-w)), z)) for q, u in zip(p, out)]
    A, B = [level(z, o, 0.) for z, o in levels], [level(z, 0., wall) for z, _ in levels]
    ends = [int(np.abs(np.linalg.norm(p-np.array(c), axis=1)).argmin()) for c in ((.64, -.33), (.96, -.50), (.70, -.712), (.262, -.45))]
    for j in range(len(levels)-1):
        for i in range(n):
            k = (i+1) % n
            a, b = [A[j][i], A[j][k], A[j+1][k], A[j+1][i]], [B[j][i], B[j][k], B[j+1][k], B[j+1][i]]
            near = min(min((i-e) % n, (e-1-i) % n) for e in ends)
            hole = 1 <= j <= rows and (i % 2 == 0 and j <= rows-2)
            slot = j in (rows-1, rows) and near < 2
            if slot:                                        # the grip's opening, two rows high
                for s in range(4):
                    t = (s+1) % 4
                    other = {0: slot and j == rows, 2: j == rows-1,
                             1: min((i+1-e) % n for e in ends) < 2 or min((e-2-i) % n for e in ends) < 2,
                             3: min((i-1-e) % n for e in ends) < 2 or min((e-i) % n for e in ends) < 2}[s]
                    if not other:
                        bm.faces.new((a[s], a[t], b[t], b[s]))
                continue
            if not hole:
                bm.faces.new(a)
                if j:                                       # inside, the basket's floor lies one level above its foot
                    bm.faces.new(b)
                continue
            u = [[bm.verts.new(sum((v.co*w for v, w in zip(q, c)), __import__('mathutils').Vector())) for c in ((.66, .14, .035, .165),
                    (.14, .66, .165, .035), (.035, .165, .66, .14), (.165, .035, .14, .66))] for q in (a, b)]
            for s in range(4):
                t = (s+1) % 4
                bm.faces.new((a[s], a[t], u[0][t], u[0][s]))
                bm.faces.new((b[s], b[t], u[1][t], u[1][s]))
                bm.faces.new((u[0][s], u[0][t], u[1][t], u[1][s]))
    for i in range(n):
        k = (i+1) % n
        bm.faces.new((A[-1][i], A[-1][k], B[-1][k], B[-1][i]))
    bm.faces.new(A[0])
    bm.faces.new(B[1])
    basket = K._object('basket', bm, white)
    K.paint(basket, grey, lambda c, m: c.z > lip-.002 and min(np.hypot(c.x-p[e][0], c.y-p[e][1]) for e in ends) < .062)
    dark, red = K.material('hip_stool', (.06, .06, .065), .8), K.material('hip_red', (.60, .10, .06), .5)
    tub = K.extrude('tub', K.rounded_rect((.990, -.700), (1.090, -.445), .045, 8), foot, rim-.004, red, .010, 2)
    return [basket, tub, K.box('stool', (.33, -.66, GROUND+.0002), (1.19, -.40, foot-.0004), dark, .004, 1)]


OUT = [(0, 0), (.0330, 0), (.0360, .0006), (.0480, .0045), (.0595, .0105), (.0670, .0158), (.0722, .0212), (.0753, .0270),
       (.0771, .0320), (.0783, .0370), (.07915, .0415), (.07995, .0460), (.0808, .0505), (.0817, .0550), (.08245, .0593),
       (.0832, .0636), (.0839, .0678), (.0845, .0712)]


GREY, HIGH, THICK = (.545, .54, .555), .0724, .0030
