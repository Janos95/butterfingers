"""DROID's IRIS lab, a glass meeting room with black chairs round a birch table, and the cloths, the paper doily and the marker that lie on it."""
from math import cos, pi, sin

import numpy as np

from models import kit as K
from models.lab_tableware import Heap, _weave


@K.model
def meeting_room(ground=-.845):
    """Meeting room at an angle of 40 degrees to the arm: dark carpet, white walls, a wooden door, an orange bench, five black chairs with mesh backs. x and y are the arm's, z = 0 its base."""
    carpet = K.material('casserole_dark_carpet', rough=.98, image=_weave(K.TEX/'casserole_dark_carpet.jpg', [.085, .088, .092], [.030, .032, .036], 27))
    wall, board = K.material('casserole_white_wall', (.74, .75, .75), .8), K.material('casserole_board', (.86, .87, .88), .3)
    skirt = K.material('casserole_skirting', (.03, .03, .032), .5)
    wood, glass = K.material('casserole_wood', (.55, .33, .12), .45), K.material('casserole_pane', (.34, .37, .39), .15)
    lamp = K.material('casserole_lamp_meeting', (1., .98, .95), .5, emit=8.)
    orange, net = K.material('casserole_bench', (.72, .17, .06), .9), K.material('casserole_net', (.022, .023, .026), .85)
    frame = K.material('casserole_frame', (.030, .031, .034), .4)
    chrome, cushion = K.material('casserole_chrome', (.70, .70, .70), .2, .9), K.material('casserole_blue_seat', (.055, .075, .11), .95)
    x0, x1, y0, y1, h, g = -2.6, 3.3, -3.8, 2.28, 1.85, ground+.0002
    room = [K.slab('floor', (x0-.1, y0-.1, ground-.08), (x1+.1, y1+.1, ground), carpet, .9, 0),
            K.box('ceiling', (x0-.1, y0-.1, h), (x1+.1, y1+.1, h+.08), wall)]
    room += [K.box('wall_x', (x1, y0-.1, g), (x1+.1, y1+.1, h-.0002), wall), K.box('wall_x0', (x0-.1, y0-.1, g), (x0, y1+.1, h-.0002), wall)]
    room += [K.box('wall_y', (x0+.0002, y1, g), (x1-.0002, y1+.1, h-.0002), wall), K.box('wall_y0', (x0+.0002, y0-.1, g), (x1-.0002, y0, h-.0002), wall)]
    room += [K.box('board', (x1-.03, -1.5, ground+.12), (x1-.0002, 1.9, h-.3), board, .004, 1),
             K.box('skirt_x', (x1-.02, y0+.03, g), (x1-.0002, y1-.03, ground+.10), skirt),
             K.box('skirt_y', (x0+.03, y1-.02, g), (1.9, y1-.0002, ground+.10), skirt)]
    room += [K.box('post', (2.0, y1-.10, g), (2.14, y1-.0002, h-.0004), wood)]
    room += [K.box('door', (1.74, y0+.0002, g), (2.78, y0+.05, ground+2.1), wood),
             K.box('door_pane', (1.90, y0+.0502, ground+.25), (2.62, y0+.056, ground+1.95), glass),
             K.box('window', (-2.4, y0+.0002, ground+.45), (1.5, y0+.02, ground+2.1), glass)]
    room += [K.box('bench', (-1.80, -3.65, ground+.12), (-.10, -3.15, ground+.44), orange, .02, 3),
             K.box('bench_foot', (-1.70, -3.60, g), (-.20, -3.20, ground+.1198), skirt)]
    room += [K.box(f'lamp_{i}', (x-.3, y-.3, h-.02), (x+.3, y+.3, h-.0002), lamp, .004,
                   1) for i, (x, y) in enumerate(((.6, -.4), (2.2, .8), (2.2, -1.8), (-.9, 1.2), (-1.2, -1.2), (.5, -2.7)))]
    parts = [K.move(p, rot=(0, 0, 40)) for p in K.cut_up(room)]

    def chair(i, x, y, yaw, seat=net):
        """Four chrome legs, a flat seat, arm rests, a back of black mesh; it faces local -y."""
        out = [K.extrude(f'seat_{i}', K.rounded_rect((-.23, -.24), (.23, .22), .06, 6), .415, .455, seat, .012, 3)]
        rows = []
        for z, y_, w in ((.52, .235, .205), (.62, .248, .222), (.74, .262, .225), (.84, .280, .215), (.885, .290, .200)):
            u = np.linspace(-1, 1, 13)
            rows.append([(w*a, y_-.035*a*a-.008, z) for a in u]+[(w*a, y_-.035*a*a+.008, z) for a in u[::-1]])
        out.append(K.loft(f'back_{i}', rows, net))
        for s in (1, -1):
            out.append(K.sweep(f'arm_{i}{s}',
                               K.smooth([(s*.275, -.20, .40), (s*.283, -.19, .60), (s*.283, -.12, .645), (s*.280, .10, .650), (s*.255, .22, .64)], 5),
                               K.rounded_rect((-.018, -.010), (.018, .010), .004, 3), frame, (s, 0, 0)))
            out.append(K.sweep(f'leg_{i}{s}', K.smooth([(s*.27, -.27, .009), (s*.265, -.20, .20), (s*.245, -.10, .395)], 5),
                               K.circle(.009, 10), chrome, (1, 0, 0)))
            out.append(K.sweep(f'hind_{i}{s}', K.smooth([(s*.27, .30, .009), (s*.262, .22, .20), (s*.240, .10, .395)], 5),
                               K.circle(.009, 10), chrome, (1, 0, 0)))
            out.append(K.sweep(f'stay_{i}{s}', K.smooth([(s*.200, .15, .42), (s*.205, .225, .47), (s*.200, .245, .56)], 5),
                               K.rounded_rect((-.012, -.006), (.012, .006), .003, 3), frame, (1, 0, 0)))
        out.append(K.box(f'rail_{i}', (-.262, -.12, .3952), (.262, -.08, .4148), frame, .003, 1))
        return [K.move(p, (x, y, g), (0, 0, yaw)) for p in out]
    parts += chair(0, .25, 1.15, 27)+chair(1, 1.30, -.36, 205)+chair(2, .80, -.75, 57, cushion)+chair(3, .45, -1.27, 169)+chair(4, -.16, -1.07, 113)
    return parts


class Thrown(Heap):
    """A heap whose folds are deep and run about along the cloth, as in a cloth that was thrown down."""

    def __init__(self, outline, mid, h, seed, along, low=.16, folds=7, n=200):
        self.low = low
        super().__init__(outline, mid, h, seed, 1, n)
        g = np.random.default_rng(seed)
        self.waves = [(f*np.array([-sin(t), cos(t)]), p, k, f*.5*np.array([cos(t), sin(t)]), b) for t, f, p, k, b in
                      zip(np.radians(along+g.normal(0, 28, folds)), g.uniform(28, 62, folds), g.uniform(0, 2*pi, folds),
                          g.uniform(.5, 1, folds), g.uniform(.3, .9, folds))]

    def height(self, x, y):
        d = np.array([x, y])-self.mid
        s = min(np.hypot(*d)/np.interp(np.arctan2(d[1], d[0]), self.a, self.r, period=2*pi), 1)
        w = [k*(1-abs(sin(f @ d+p+b*sin(e @ d*.6+p)))) for f, p, k, e, b in self.waves]
        w = sum(v*v for v in w)/sum(k*k for _, _, k, _, _ in self.waves)
        return self.h*(1-s**4)**.6*(self.low+(1.41-self.low)*w)


@K.model
def cloths(middle=(.739, .195), rim=.450):
    """Two blue denim cloths and a coral one, thrown over the far half of the table. z = 0 is the table, x and y are the arm's; nothing goes past the table's rim (in the recording two ends hang over it)."""
    blue = K.material('casserole_denim', rough=.95, image=_weave(K.TEX/'casserole_denim.jpg', [.075, .105, .24], [.022, .034, .095], 31))
    coral = K.material('casserole_coral', rough=.95, image=_weave(K.TEX/'casserole_coral.jpg', [.80, .25, .17], [.60, .145, .095], 33))

    def on(outline):
        q = np.array(outline)-middle
        n = np.hypot(*q.T)
        return [tuple(p) for p in np.array(middle)+q*np.minimum(1, rim/n)[:, None]]
    front = Thrown(on([(.700, .034), (.752, -.010), (.790, .015), (.845, .060), (.880, .160), (.885, .300), (.880, .440),
                       (.830, .505), (.735, .515), (.660, .480), (.606, .441), (.597, .380), (.588, .325), (.555, .272),
                     (.505, .252), (.535, .212), (.585, .140), (.605, .112), (.642, .104)]), (.72, .27), .058, 12, 60)
    back = Thrown(on([(.960, -.140), (1.06, -.150), (1.12, -.02), (1.20, .10), (1.20, .28), (1.12, .42), (1.00, .44), (.970, .30), (.970, .08)]),
                  (1.05, .14), .050, 5, 80)
    red = Thrown(on([(.890, -.215), (.940, -.240), (.985, -.210), (.985, -.090), (.990, .020), (1.010, .110), (1.010, .220),
                     (.985, .330), (.990, .440), (1.020, .560), (.930, .600), (.860, .500), (.862, .380), (.860, .260),
                   (.835, .170), (.820, .070), (.835, -.050), (.860, -.140)]), (.92, .18), .085, 9, 95, .62)
    return [front.mesh('denim', blue, 30), back.mesh('denim_back', blue, 24), red.mesh('coral', coral, 26)]


@K.model
def doily(r=.092):
    """Round white paper doily with a scalloped edge, on z = 0."""
    paper = K.material('casserole_paper', (.90, .90, .92), .8)
    outline = [((r-.006+.006*abs(cos(6*a)))*cos(a), (r-.006+.006*abs(cos(6*a)))*sin(a)) for a in (2*pi*k/144 for k in range(144))]
    ob = K.extrude('doily', outline, 0, .0008, paper)
    return [ob]
