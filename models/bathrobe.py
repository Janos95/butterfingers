"""Bathrobe. Dimensions in mm throughout."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(x):
    return np.asarray(x, float)/1000


def block(name, a, b, mat, r=0):
    return K.box(name, mm(a), mm(b), mat, r/1000)


def spin(name, profile, mat, at=(0, 0, 0), rot=(0, 0, 0), n=32):
    return K.move(K.revolve(name, mm(profile), mat, n), mm(at), rot)


def rod(name, r, h, mat, at, rot=(0, 0, 0)):
    return spin(name, [(0, 0), (r, 0), (r, h), (0, h)], mat, at, rot, 24)


@model
def water_bottle_for_robe():
    pet = K.material('pet', (.87, .96, 1), .23, clear=.97)
    cap = K.material('cap', (.95, .95, .92))
    body = [(0, 0), (28, 0), (33, 6)]
    for h in range(10, 145, 10):
        body.extend([(33, h), (31.5, h+2), (33, h+4)])
    body.extend([(32, 151), (28, 163), (14, 177), (14, 189)])
    inside = [(r-.35, h) for r, h in body[-1:1:-1]]
    return [spin('bottle', body+inside+[(27, 1), (0, 1)], pet),
            spin('cap', [(0, 189), (14, 189), (14, 179), (15, 179), (15, 183), (15, 187),
                         (15, 190), (0, 190)], cap)]


@model
def bathrobe_rack():
    chrome = K.material('rail', (.68, .68, .69), .29, .8)
    fleece = K.material('plush', (.21, .28, .41), .96)
    parts = [rod('bar', 13, 640, chrome, (0, -320, 384), (-90, 0, 0)),
             rod('upright', 12, 1170, chrome, (0, 267, -786)),
             block('back', (70, -182, -510), (78, 182, 384), fleece, 3)]
    for y in (-151, 151):
        parts.append(spin('sleeve', [(44, 0), (50, 0), (50, 660), (44, 660)], fleece, (9, y, -290)))
    return parts


@model
def low_desk():
    from models.room import lamps
    m = K.material('laminate', (.17, .16, .15))
    return [block('desk', (-100, -670, -32), (730, 30, 0), m),
            block('wall', (940, -1500, -800), (980, 1500, 1500), m),
            block('floor', (-1000, -1500, -820), (980, 1500, -786), m),
            *lamps([(-.2, .21), (.17, .1), (.65, -.2)], 1.27)]
