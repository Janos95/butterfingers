"""Board with metal eyes for threading a cord."""
from math import cos, pi, radians, sin

from models import kit as K

# Eyes in the order in which the cord runs: x, y of the stem on the board and the direction in which the cord goes through, degrees. Metres, 2.5 times the real board (see sims/cord_through_eyes/cord_through_eyes.py).
EYES = ((-.041, .056, 28.), (-.004, .064, -4.), (.033, .054, -32.), (.049, .021, -78.), (.041, -.030, -118.), (-.002, -.058, 180.), (-.049, -.036, 137.))
HOLE, WIRE, UP = .0060, .0016, .0170                     # half the opening, half the wire, height of the middle over the board


@K.model
def eye_board(half=.080, thick=.022):
    """z = 0 is the top of the board."""
    white, dark = K.material('espresso_board', (.86, .87, .88), .5), K.material('espresso_board_foot', (.10, .11, .13), .7)
    steel = K.material('espresso_eye', (.66, .66, .67), .25, 1.)
    parts = [K.box('board', (-half, -half, -.008), (half, half, 0), white, .002, 2),
             K.box('foot', (-half, -half, -thick), (half, half, -.0081), dark, .001, 2)]
    for k, (x, y, a) in enumerate(EYES):
        n, m, R = 28, 8, HOLE+WIRE
        # the ring stands upright, its axis along the cord's direction
        u, v = (-sin(radians(a)), cos(radians(a))), (cos(radians(a)), sin(radians(a)))
        def at(i, j):
            p, q = 2*pi*i/n, 2*pi*(j+.5)/m
            r, s = R+WIRE*cos(q), WIRE*sin(q)
            return (x+u[0]*r*cos(p)+v[0]*s, y+u[1]*r*cos(p)+v[1]*s, UP+r*sin(p))
        import bmesh
        bm = bmesh.new()
        V = [[bm.verts.new(at(i, j)) for j in range(m)] for i in range(n)]
        for i in range(n):
            for j in range(m):
                bm.faces.new((V[i][j], V[(i+1) % n][j], V[(i+1) % n][(j+1) % m], V[i][(j+1) % m]))
        parts.append(K._object(f'eye_{k}', bm, steel))
        parts.append(K.move(K.revolve(f'stem_{k}', [(0, -.004), (.0017, -.004), (.0017, UP-HOLE-WIRE), (0, UP-HOLE-WIRE)], steel, 12), (x, y, 0)))
    return parts


@K.model
def eye_blue_table(ground=-.75, glow=11.):
    blue, floor = K.material('espresso_blue', (.13, .19, .27), .8), K.material('espresso_hall_floor', (.62, .68, .72), .4)
    lamp, paint = K.material('espresso_lamp_c', (1., .97, .92), .8, emit=glow), K.material('espresso_paint', (.80, .80, .78), .85)
    parts = [K.box('top', (-.60, -.45, -.03), (.60, .45, 0), blue, .004, 2),
             K.box('block', (-.40, -.30, ground), (.40, .30, -.0305), paint),
             K.box('floor', (-2.2, -2.2, ground-.05), (2.2, 2.2, ground), floor),
             K.box('ceiling', (-2.2, -2.2, 1.5), (2.2, 2.2, 1.55), paint),
             K.box('lamp_1', (-1., -.8, 1.48), (-.3, -.4, 1.495), lamp), K.box('lamp_2', (.3, .3, 1.48), (1., .7, 1.495), lamp)]
    return parts+[K.box(f'wall_{i}', a, b, paint) for i, (a, b) in enumerate((((-2.25, -2.2, ground), (-2.2, 2.2, 1.5)),
            ((2.2, -2.2, ground), (2.25, 2.2, 1.5)), ((-2.2, 2.2, ground), (2.2, 2.25, 1.5)),
            ((-2.2, -2.25, ground), (2.2, -2.2, 1.5))))]
