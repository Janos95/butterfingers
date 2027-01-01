"""Motor of a robot joint in five parts (Unitree G1 Dex1 Assembling Motor, Apache-2.0)."""
from math import cos, pi, radians, sin
from models import kit as K

N = 28  # sides of the round parts that fit into each other (play is 0.5 mm)


def around(r):
    return r/cos(pi/N)  # a hole is drawn around its circle, a peg inside it


def palette():
    return [K.material('motor_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]


def points(name, base, tip, mat):
    prof = K.mm([(0, min(base, tip)), (1.1, base), (0, max(base, tip))])
    return [K.move(K.revolve(f'{name}{k}', prof, mat, 6),
                   (.0086*cos(radians(a)), .0086*sin(radians(a)), 0))
            for k, a in enumerate((30, 150, 270))]


@K.model
def motor_table():
    white = palette()[4]
    light = K.material('motor_light', (1., .985, .96), .5, emit=12.)
    return [K.box('light', (-.440, -.620, 1.280), (.360, .080, 1.290), light),
            K.box('top', (-.560, -.440, -.030), (.560, .440, 0), white),
            K.box('wall', (-.600, .440, -.600), (.600, .470, .900), white)]


@K.model
def actuator_stator():
    black, steel, *_ = palette()
    copper = K.material('motor_copper', (.78, .34, .17), .32, .58)
    cup = K.revolve('housing', K.mm([(0, 0), (46, 0), (48, 2), (48, 36), (45.65, 36),
                                     (45.35, 35.7), (45.35, 4), (0, 4)]), steel)
    K.cut(cup, K.box('notch', (-.006, .043, .029), (.006, .049, .037), black))
    parts = [cup,
             K.revolve('core', K.mm([(12, 4), (40.3, 4), (40.3, 28), (40, 28.3), (12, 28.3)]), steel),
             K.revolve('bore', K.mm([(around(7.8), 4), (12, 4), (12, 28.3),
                                     (around(10.6), 28.3), (around(10.6), 23.4), (around(7.8), 23.4)]), steel, N),
             *points('seat', 23.3, 24.2, steel),  # bearing stands on three points: a full ring rattles
             K.tube('iron', .025, .0399, .0283, .0286, black, 64)]
    for angle in range(0, 360, 10):
        parts.append(K.move(K.box('coil', (.029, -.00215, .0286), (.0397, .00215, .031), copper, .0008, 2),
                            rot=(0, 0, angle)))
    return parts


@K.model
def actuator_bearing():
    steel = palette()[1]
    # One part: a seal standing 0.01 mm proud gave kicks from its side wall.
    prof = [(around(7.1), 0), (9.9, 0), (10, .1), (10, 4.9), (9.9, 5),
            (around(7.1), 5), (around(7), 4.9), (around(7), .1)]
    return [K.revolve('race', K.mm(prof), steel, N)]


@K.model
def actuator_rotor():
    black, steel, _, gold, _, _ = palette()
    # Rim underside is z = 0; shaft extends 6 mm below it.
    parts = [K.revolve('rotor', K.mm([(41.3, 0), (44.3, 0), (44.6, .3), (44.6, 21.8),
                                      (44.3, 22), (41, 22), (41, .3)]), black),
             K.revolve('hub', K.mm([(5, 18), (10.2, 18), (10.2, 19), (14, 19), (14, 22),
                                    (9.5, 22), (9.5, 26.5), (9.2, 26.8), (5, 26.8)]), steel),
             *points('shoulder', 18.1, 17.21, steel),
             K.revolve('axle', K.mm([(0, -6), (6, -6), (6.4, -5.6), (6.4, 17.2), (5, 17.2),
                                     (5, 26.8), (3.5, 26.8), (3.5, 20), (0, 20)]), gold, N)]
    for angle in range(0, 360, 60):
        parts.append(K.move(K.box('spoke', (.012, -.0033, .0199), (.0425, .0033, .022), steel, .00045, 2),
                            rot=(0, 0, angle)))
    return parts


@K.model
def actuator_plate():
    black, steel, blue, gold, white, _ = palette()
    lip = K.revolve('skirt', K.mm([(45.8, 0), (48, 0), (48, 7), (34.5, 7), (34.5, 14),
                                   (33.5, 15), (0, 15), (0, 10), (32, 10), (32, 4), (45.8, 4)]), steel)
    K.cut(lip, K.box('notch', (-.006, .044, -.001), (.006, .049, .003), black))
    parts = [lip,
             K.tube('board', .0115, .030, .0054, .010, blue, 64),
             K.tube('pilot', .010, .0115, .001, .010, white, 64)]
    for angle in range(0, 360, 30):
        parts.append(K.move(K.box('contact', (.021, -.002, .0049), (.026, .002, .0054), gold), rot=(0, 0, angle)))
    return parts
