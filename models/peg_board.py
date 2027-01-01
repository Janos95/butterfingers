"""Assembly board 2 of the Functional Manipulation Benchmark (Luo et al. 2024, functional-manipulation-benchmark.github.io, data and CAD files CC BY 4.0): the printed parts with the
measures of the CAD file ("Board 2.step", millimetres read from its faces), the stand for changing the grip, and the grey bin they lie in, measured in the recording FMB board_2 trajectory_4_8.

Every part has its origin in the middle of its foot; x, y as in the CAD file."""
from math import cos, pi, sin

import numpy as np

from models import kit as K, textures as T

mm = .001


def _printed(name, rgb):
    return K.material(f'pegboard_{name}', rgb, .42)


def _hole(x, y, r, lo, hi, mat):
    return K.move(K.extrude('drill', K.circle(r, 48), lo, hi, mat), (x, y, 0))


@K.model
def purple_slot_board():
    """Purple board, 230 x 230 x 50: a slot for the brown bar and across it a deeper one for the green arch, both 2 mm wider all round, and two blind holes of 19 mm, 15 mm deep, below the ends of the bar."""
    m = _printed('purple', (.50, .43, .93))
    b = K.box('board', (-.115, -.115, 0), (.115, .115, .050), m)
    K.cut(b, K.box('slot', (-.092, -.017, .030), (.092, .017, .06), m))
    K.cut(b, K.box('deep', (-.017, -.052, .005), (.017, .052, .06), m))
    for x in (-.075, .075):
        K.cut(b, _hole(x, 0, .0095, .015, .06, m))
    return [b]


@K.model
def brown_slot_bar():
    """Brown bar, 180 x 30 x 100, with a tower in the middle and a hole of 19 mm through each arm. z = 0 is its under side."""
    m = _printed('brown', (.36, .22, .13))
    o = [(-.090, 0), (-.017, 0), (-.017, .030), (.017, .030), (.017, 0), (.090, 0), (.090, .030), (.030, .030),
         (.030, .100), (-.030, .100), (-.030, .030), (-.090, .030)]
    b = K.extrude('bar', o, -.015, .015, m, axes='xzy')
    for x in (-.075, .075):
        K.cut(b, _hole(x, 0, .0095, -.01, .04, m))
    return [b]


@K.model
def green_slot_arch():
    """Green piece with two towers, 30 x 100 x 100, that stands across under the bar."""
    o = [(-.050, 0), (.050, 0), (.050, .100), (.020, .100), (.020, .055), (-.020, .055), (-.020, .100), (-.050, .100)]
    return [K.extrude('arch', o, -.015, .015, _printed('green', (.18, .83, .47)), axes='yzx')]


@K.model
def red_round_peg(rgb=(.90, .07, .09), name='red'):
    """Stepped peg, 100 long: a round pin of 15 mm, 45 long, and on it a six-sided part, 20 mm over its flats, 55 long. Stands on the pin. The six-sided part has points every 5 mm, for the jaws."""
    m = _printed(name, rgb)
    r, n, six = .0075, 48, .020/3**.5
    pin = [[(r*cos(2*pi*k/n), r*sin(2*pi*k/n), z) for k in range(n)] for z in (0, .0451)]
    K_six = [(six*cos(pi*k/3), six*sin(pi*k/3)) for k in range(6)]
    around = [tuple(np.array(a)*(1-t)+np.array(b)*t) for a, b in zip(K_six, K_six[1:]+K_six[:1]) for t in (0, .25, .5, .75)]
    head = [[(*p, z) for p in around] for z in np.linspace(.045, .100, 12)]
    return [K.join(K.loft('peg', head, m), K.loft('pin', pin, m))]


@K.model
def black_stand(wall=.0480, foot=.0561, top=(.0831, .0382), bolt=.0325):
    """Black stand for changing the grip: an upright wall (x = 0) and one that leans outwards by 40 degrees, 7 mm thick, 120 long, screwed to the bin with two bolts. The CAD file ("board fixture.step")
    has a wall of 57 mm and a foot 11 mm wider; the one in the film was measured in seven pictures: height of the wall, foot, top of the leaning wall, place of the bolts."""
    m, steel = _printed('black', (.075, .068, .055)), K.material('pegboard_bolt', (.75, .75, .74), .25, .9)
    (x, z), t = top, .007
    u = np.array([x-foot, z-t])/np.hypot(x-foot, z-t)
    out = np.array([u[1], -u[0]])*t
    low = np.array([foot, t])+out
    low = low+u*(-low[1]/u[1])
    o = [(0, 0), tuple(low), (x+out[0], z+out[1]), (x, z), (foot, t), (t, t), (t, wall), (0, wall)]
    s = K.extrude('stand', o[::-1], 0, .120, m, axes='xzy')
    parts = [s]
    for i, y in enumerate((.0475, .0975)):
        parts.append(K.move(K.revolve(f'bolt_{i}',
                                      [(0, 0), (.0048, 0), (.0050, .0004), (.0050, .0046), (.0046, .0050), (.0026, .0050), (.0026, .0024), (0, .0024)],
                                      steel, 24), (bolt, y, t+.0001)))
    return parts


def _paint(path):
    """Hammered grey spray paint, uneven as in the film."""
    n = 1024
    t, f = T._noise(n, n, (5, 7), 41), T._noise(n, n, (120, 120), 42)
    return T._save(path, T._mix([.27, .30, .30], [.40, .43, .43], np.clip(.75*t+.25*f, 0, 1)))


@K.model
def grey_bin(x=(.301, .845), y=(-.370, .262), lean=.6, height=.135, ground=-.74):
    """The grey sprayed bin on its table: flat floor (z = 0), four walls that lean outwards, a black seam along the floor. Measured: floor and seams, lean and height of the walls to about 15 %.
    x, y are the robot's. What lies outside the bin is not in the films: a plain table and a plain laboratory."""
    paint, seam = K.material('pegboard_paint', rough=.45, image=_paint(K.TEX/'pegboard_paint.jpg')), K.material('pegboard_seam', (.015, .015, .015), .6)
    t, d = .004, lean*height
    parts = [K.box_uv(K.box('bin_floor', (x[0]-t, y[0]-t, -t), (x[1]+t, y[1]+t, 0), paint), .6)]
    s = .0025                                            # the seam: a bead in the corner
    c = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1])]
    grow = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    for i in range(4):
        j = (i+1) % 4
        a, b, ga, gb = c[i], c[j], grow[i], grow[j]
        at = lambda p, g, out, z: (p[0]+g[0]*out, p[1]+g[1]*out, z)
        w = [[at(p, g, .0003, .0002), at(p, g, .0003+d, height), at(p, g, d+t+.0003, height), at(p, g, t+.0003, .0002)] for p, g in ((a, ga), (b, gb))]
        parts.append(K.box_uv(K.loft(f'bin_wall_{i}', w, paint), .6))
        parts.append(K.loft(f'seam_{i}',
                            [[at(p, g, -s, .0002), at(p, g, -.0003, .0002), at(p, g, -.0003+lean*s, .0002+s)] for p, g in ((a, ga), (b, gb))],
                            seam))
    white, leg = K.material('pegboard_table', (.80, .80, .78), .4), K.material('pegboard_leg', (.30, .31, .32), .4, .6)
    parts.append(K.box('table', (-.35, -.75, -.0445), (1.15, .75, -.0045), white, .003, 2))
    parts += [K.box(f'leg_{i}', (u-.03, v-.03, ground), (u+.03, v+.03, -.0447),
                    leg) for i, (u, v) in enumerate(((-.27, -.67), (1.07, -.67), (-.27, .67), (1.07, .67)))]
    return K.cut_up(parts)


@K.model
def peg_assembly_lab(ground=-.74):
    """A plain laboratory round it; invented, no film shows it."""
    from models.room import ceiling, lamps
    wall, floor = K.material('lab_wall', (.80, .81, .80), .85), K.material('lab_floor', rough=.5, image=T.concrete(K.TEX/'concrete.jpg'))
    x0, x1, y0, y1, h = -2.4, 3., -2.6, 2.6, 2.3
    parts = [K.box_uv(K.box('floor', (x0-.2, y0-.2, ground-.1), (x1+.2, y1+.2, ground), floor), 2.4),
             K.box('wall_0', (x0-.2, y0, ground), (x0, y1, h), wall),
             K.box('wall_1', (x1, y0, ground), (x1+.2, y1, h), wall),
             K.box('wall_2', (x0-.2, y0-.2, ground), (x1+.2, y0, h), wall),
             K.box('wall_3', (x0-.2, y1, ground), (x1+.2, y1+.2, h), wall),
             K.box('ceiling', (x0-.2, y0-.2, h), (x1+.2, y1+.2, h+.1), wall)]
    return K.cut_up(parts)+lamps([(.4, -1.1), (.4, 1.1), (1.9, 0.), (-1.2, 0.)], h)
