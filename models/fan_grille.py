"""Fan head on its stand and its rear wire grille, for fan_grille (HomER v2, video 724, CC BY 4.0). Millimetres here."""
from math import cos, pi, radians, sin

from models import kit as K

PINS = (90., 210., 330.)                                 # degrees round the shaft
CIRCLE, PIN, HOLE = 28., 2.0, 2.4                        # mm: pin circle, radii
COLLAR, BORE = 19.7, 20.4
SEAT, TILT = (0, 0, 235.), 60.                           # middle of the motor's front face; the shaft points along x, 30 degrees up



def at(ob, xyz):
    return K.move(ob, [a*.001 for a in xyz])


@K.model
def fan_grille(wires=60):
    """Rear grille, 40 cm. z = 0 the back of its middle plate, which lies against the motor; the wires bow to +z, the blades' side, as does the ring that the hand takes."""
    white, grey = K.material('grinder_grille', (.84, .85, .83), .4), K.material('grinder_grille_plate', (.66, .68, .68), .5)
    up = [2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5]
    plate = K.revolve('plate', K.mm([(BORE+.8, 0), (24, 0), (33, 0), (45, 0), (60, 0), (60, 3), (45, 3), (36, 3),
            *[(36, z) for z in up[1:]], (33, 14.5), (33, 3), (24, 3), (BORE, 3), (BORE, .8)]), grey, 120)
    for a in PINS:
        x, y = CIRCLE*cos(radians(a)), CIRCLE*sin(radians(a))
        r = HOLE/cos(pi/24)
        K.cut(plate, at(K.revolve('hole', K.mm([(0, -1), (r+1.5, -1), (r+.5, 0), (r, .5), (r, 4), (0, 4)]), grey, 24), (x, y, 0)))
    plate.name = 'plate'
    parts = [plate]
    path = K.smooth([(58, 0, 1.9), (90, 0, 1.9), (125, 0, 2.4), (160, 0, 9), (185, 0, 24), (197, 0, 45)], 3)
    hexa = [(1.2*cos(2*pi*k/6), 1.2*sin(2*pi*k/6)) for k in range(6)]
    for i in range(wires):
        parts.append(K.move(K.sweep(f'wire_{i}', [(p[0]*.001, 0, p[2]*.001) for p in path], [(a*.001, b*.001) for a, b in hexa], white, up=(0, 1, 0)),
                            rot=(0, 0, 360*(i+.5)/wires)))
    for name, r, z, t in (('ring_1', 125, 5., 1.5), ('ring_2', 172, 17.5, 1.5), ('rim', 197, 45.5, 3.)):
        parts.append(K.revolve(name, K.mm([(r+t*cos(2*pi*k/8), z+t*sin(2*pi*k/8)) for k in range(8)]), white, 90))
    return parts


@K.model
def fan_motor():
    """Table fan without grille and blades. z = 0 the table, the origin below the middle of the motor's front face."""
    white, steel = K.material('grinder_fan_white', (.86, .86, .83), .4), K.material('grinder_fan_steel', (.72, .72, .74), .3, .8)
    base = K.material('grinder_fan_base', (.80, .81, .80), .45)
    body = K.revolve('body', K.mm([(0, -100), (30, -98), (48, -84), (55, -55), (54, -20), (48, -3), (45, 0), (32, 0),
                                   (COLLAR, 0), (COLLAR, 6), (COLLAR, 11), (COLLAR-2.2, 14), (12, 14), (12, 20),
                                   (0, 20)]), white, 96)
    shaft = K.revolve('shaft', K.mm([(0, 20.05), (4, 20.05), (4, 38), (3, 40), (0, 40)]), steel, 24)
    parts = [body, shaft]
    for i, a in enumerate(PINS):
        parts.append(at(K.revolve(f'pin_{i}', K.mm([(0, .02), (PIN, .02), (PIN, 4.5), (PIN-1., 6.5), (0, 6.5)]), white, 24),
                        (CIRCLE*cos(radians(a)), CIRCLE*sin(radians(a)), 0)))
    for ob in parts:
        K.move(ob, [a*.001 for a in SEAT], (0, TILT, 0))
    parts += [at(K.revolve('column', K.mm([(0, 22.1), (22, 22.1), (17, 50), (17, 165), (0, 165)]), white, 40), (-52, 0, 0)),
              at(K.revolve('foot', K.mm([(0, 0), (100, 0), (100, 10), (90, 20), (25, 22), (0, 22)]), base, 72), (-52, 0, 0)),
              K.box('knob', (-.064, -.006, .250), (-.050, .006, .294), white)]
    return parts


@K.model
def fan_table():
    t = K.material('grinder_ochre', (.62, .50, .24), .8)
    return [K.box('table', (-.5, -.78, -.03), (.95, .36, 0), t)]
