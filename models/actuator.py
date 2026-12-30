"""Motor of a robot joint in five parts (Unitree G1 Dex1 Assembling Motor, Apache-2.0). Dimensions in mm in the calls."""
import numpy as np
from models import kit as K
from models.kit import model


def box(name, lo, hi, color, radius=0):
    return K.box(name, np.array(lo)*.001, np.array(hi)*.001, color, radius*.001, 2)


def lamp():
    light = K.material('motor_light', (1., .985, .96), .5, emit=12.)
    return box('light', (-440, -620, 1280), (360, 80, 1290), light)


def palette():
    return [K.material('motor_'+name, rgb, .42, metal) for name, rgb, metal in [
        ('black', (.028, .032, .038), 0), ('steel', (.52, .54, .56), .55),
        ('board', (.02, .11, .16), 0), ('gold', (.88, .56, .13), .4),
        ('white', (.8, .8, .78), 0), ('red', (.67, .045, .026), 0)]]


@model
def motor_table():
    white = palette()[4]
    return [lamp(), box('top', (-560, -440, -30), (560, 440, 0), white),
            box('wall', (-600, 440, -600), (600, 470, 900), white)]


N = 28                                                  # sides of the round parts that fit into each other (the play is .5 mm)


def around(r): return r/np.cos(np.pi/N)                  # a hole is drawn around its circle, a peg inside it


def motor_part(name, profile, mat, n=64):
    return K.revolve(name, np.asarray(profile)*.001, mat, n)


def points(name, base, tip, mat):
    return [K.move(motor_part(f'{name}{k}', [(0, min(base, tip)), (1.1, base), (0, max(base, tip))], mat, 6), xyz=(.0086*np.cos(a), .0086*np.sin(a), 0)) for k, a in enumerate(np.radians((30, 150, 270)))]


@model
def actuator_stator():
    black, steel, blue, gold, white, red = palette()
    copper = K.material('motor_copper', (.78, .34, .17), .32, .58)
    cup = motor_part('housing', [(0, 0), (46, 0), (48, 2), (48, 36), (45.65, 36),
                                  (45.35, 35.7), (45.35, 4), (0, 4)], steel)
    K.cut(cup, box('notch', (-6, 43, 29), (6, 49, 37), black))
    parts = [cup,
             motor_part('core', [(12, 4), (40.3, 4), (40.3, 28), (40, 28.3), (12, 28.3)], steel),
             motor_part('bore', [(around(7.8), 4), (12, 4), (12, 28.3), (around(10.6), 28.3), (around(10.6), 23.4), (around(7.8), 23.4)], steel, N),
             *points('seat', 23.3, 24.2, steel),              # the bearing stands on three points: a full ring rattles
             motor_part('iron', [(25, 28.3), (39.9, 28.3), (39.9, 28.6), (25, 28.6)], black)]
    for angle in range(0, 360, 10):
        coil = box('coil', (29, -2.15, 28.6), (39.7, 2.15, 31), copper, .8)
        parts.append(K.move(coil, rot=(0, 0, angle)))
    return parts


@model
def actuator_bearing():
    black, steel, blue, gold, white, red = palette()
    return [motor_part('race', [(around(7.1), 0), (9.9, 0), (10, .1), (10, 4.9), (9.9, 5), (around(7.1), 5),
                                (around(7), 4.9), (around(7), .1)], steel, N)]          # one part: a seal standing .01 mm proud gave kicks from its side wall


@model
def actuator_rotor():
    black, steel, blue, gold, white, red = palette()
    # Rim underside is z=0. Shaft extends 6 mm below it.
    parts = [motor_part('rotor', [(41.3, 0), (44.3, 0), (44.6, .3), (44.6, 21.8),
                                  (44.3, 22), (41, 22), (41, .3)], black),
             motor_part('hub', [(5, 18), (10.2, 18), (10.2, 19), (14, 19), (14, 22),
                                (9.5, 22), (9.5, 26.5), (9.2, 26.8), (5, 26.8)], steel),
             *points('shoulder', 18.1, 17.21, steel),
             motor_part('axle', [(0, -6), (6, -6), (6.4, -5.6), (6.4, 17.2), (5, 17.2),
                                 (5, 26.8), (3.5, 26.8), (3.5, 20), (0, 20)], gold, N)]
    for angle in range(0, 360, 60):
        parts.append(K.move(box('spoke',(12, -3.3, 19.9), (42.5, 3.3, 22), steel, .45),rot=(0,0,angle)))
    return parts


@model
def actuator_plate():
    black, steel, blue, gold, white, red = palette()
    lip = motor_part('skirt', [(45.8, 0), (48, 0), (48, 7), (34.5, 7), (34.5, 14),
                                (33.5, 15), (0, 15), (0, 10), (32, 10), (32, 4), (45.8, 4)], steel)
    K.cut(lip, box('notch', (-6, 44, -1), (6, 49, 3), black))
    parts = [lip, motor_part('board', [(11.5, 5.4), (30, 5.4), (30, 10), (11.5, 10)], blue),
             motor_part('pilot', [(10, 1), (11.5, 1), (11.5, 10), (10, 10)], white)]
    for angle in range(0,360,30):
        parts.append(K.move(box('contact',(21,-2,4.9),(26,2,5.4),gold),rot=(0,0,angle)))
    return parts
