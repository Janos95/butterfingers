"""Front access hatch, HoloAssist R190. All local dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p, float)*.001


def box(n, a, b, m, r=0):
    return K.box(n, mm(a), mm(b), m, r*.001)


def post(n, x, z, y0, y1, r, m):
    return K.move(K.revolve(n, mm([(0, 0), (r, 0), (r, y1-y0), (0, y1-y0)]), m, 24),
                  mm([x, y0, z]), (-90, 0, 0))


@model
def service_door():
    w, offset, top, bottom = 448, 34, 227, -396
    white = K.material('paint', (.86, .87, .87), .39)
    metal = K.material('nickel', (.64, .63, .6), .3, .74)
    brass = K.material('brass', (.72, .55, .24), .29, .75)
    dark = K.material('inside', (.13, .14, .15), .5)
    parts = [box('floor', (-1700, -1900, -1200), (1100, 700, -1150), dark),
             box('left', (-w-60, 3, -770), (-w+6, 7, 450), white),
             box('right', (-9, 3, -770), (65, 7, 450), white),
             box('upper', (-w+6, 3, top-27), (-9, 7, 450), white),
             box('lower', (-w+6, 3, -770), (-9, 7, bottom+12), white),
             box('back', (-w-60, 180, -770), (65, 186, 450), dark)]
    for x in (-w-60, 61):
        parts.append(box('side', (x, 7, -770), (x+4, 180, 450), white))
    for x in (-w*.78, -w*.27):
        parts.append(post('wheel', x, -58, 79, 180, 53, metal))
        parts.append(post('hub', x, -58, 70, 79, 22, dark))
    for z in (-111, -5):
        parts.append(box('belt', (-w*.78, 83, z-2), (-w*.27, 109, z+2), dark))
    for x in (-177, -108, -39):
        parts.append(post('gauge', x, top+24, -5, 3, 20, metal))
    x = -w+offset
    door = box('leaf', (-w, -2, bottom), (0, 0, top), white)
    K.cut(door, post('bore', x, 0, -5, 5, 10, white))
    door = K.group('door', [door, K.cut(post("bezel", x, 0, -6, -2, 11, white), post("opening", x, 0, -7, 0, 8, white)),
                            post('handle', x, -45, -29, -2, 4, white),
                            post('handle', x, -141, -29, -2, 4, white),
                            K.move(K.extrude('bar', K.circle(.004), 0, .096, white), mm((x, -29, -141)))])
    blade = box('bow', (-1.25, -35, -11), (1.25, -14, 11), brass, .7)
    key = K.group('key', [blade, post('barrel', 0, 0, -14, 13, 7, brass),
                          box('cam', (-7, 10, -38), (7, 13, 0), brass)])
    key.location = (x*.001, 0, 0)
    spare = K.group('spare', [post('head', 0, -10, -1, 1, 9, brass),
                               box('bit', (-3, -1, -42), (3, 1, -18), brass)])
    spare.location = mm((x, -37, -8))
    return [*parts, door, key, spare, *lamps([(-.65, -.88), (.24, -.88)], 1.28)], dict(
        door=dict(joint='hinge', axis=[0., 0., 1.], limits=[0., 1.85], q0=np.pi/2),
        key=dict(joint='hinge', axis=[0., 1., 0.], limits=[0., np.pi/2], q0=0., on='door'),
        spare=dict(joint='hinge', axis=[0., 1., 0.], limits=[-6., 6.], q0=0., on='key'))
