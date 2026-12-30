"""Wire rail. Dimensions in millimetres except at the kit boundary."""
from math import cos, sin, pi

from models import kit as K
from models.kit import model


def m(v):
    return tuple(x/1000 for x in v)


def box(name, lo, hi, mat, r=0):
    return K.box(name, m(lo), m(hi), mat, r/1000, 2)

@model
def wire_bench(upright=False):
    parts = [box('table', (-800,-600,-32), (800,600,0), K.material('maple', (.61,.45,.29))),
            box('light', (-480,-460,1050), (480,280,1070), K.material('lamp', (1,.98,.95), emit=14.)),
            box('wall', (-900,600,-800), (900,625,1300), K.material('wall', (.75,.74,.71)))]

    if upright:
        # The end of the 24 mm rail seats 3 mm into the side of the post.
        parts.append(box('upright', (344,-350,0), (394,-260,428), K.material('wood', (.71,.46,.24))))
    return parts


@model
def wire():
    blue = K.material('blue enamel', (.055,.30,.64))
    arc = [(34*cos(i*pi/36),175+29*sin(i*pi/36),0) for i in range(-10,39)]
    path = [(0,108,0),(0,135,0),(0,141,0),(14,148,0),*arc]
    body = [(0,108,0),(23,102,0),(190,46,0),(201,39,0),(205,27,0),
            (203,13,0),(195,4,0),(181,0,0),(-181,0,0),(-195,4,0),
            (-203,13,0),(-205,27,0),(-201,39,0),(-190,46,0),(-23,102,0),(0,108,0)]
    return [K.sweep(n,list(map(m,p)),K.circle(.0015,10),blue,up=(0,0,1))
            for n,p in [('hook',path),('frame',body)]]


@model
def wire_rail():
    return [K.sweep('bar',[m((335,y,405)) for y in (-310,310)],K.circle(.012,32),
                    K.material('wood',(.71,.46,.24)))]
