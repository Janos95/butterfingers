"""Key rack. Dimensions in millimetres except at the kit boundary."""
from math import cos, sin, pi

from models import kit as K
from models.kit import model


def m(v):
    return tuple(x/1000 for x in v)


def box(name, lo, hi, mat, r=0):
    return K.box(name, m(lo), m(hi), mat, r/1000, 2)


def turn(name, profile, mat, n=40):
    return K.revolve(name, [m(p) for p in profile], mat, n)

@model
def wooden_bench():
    return [box('table', (-800,-600,-32), (800,600,0), K.material('maple', (.61,.45,.29))),
            box('light', (-480,-460,1050), (480,280,1070), K.material('lamp', (1,.98,.95), emit=14.)),
            box('wall', (-900,600,-800), (900,625,1300), K.material('wall', (.75,.74,.71)))]

@model
def wooden_key(size=5, length=95, arm=32):
    r = 1.25*size
    path = [(0,0,z) for z in range(0,int(length-r)-1,4)]
    for i in range(9):
        a = i*pi/16
        path.append((r*(1-cos(a)),0,length-r+r*sin(a)))
    path += [(x,0,length) for x in range(int(r)+3,arm-1,4)]+[(arm,0,length)]
    return [K.sweep('key',[m(p) for p in path], K.circle(size/1732.05,6),
                    K.material('oxide',(.027,.026,.03),.45,.42),up=(0,1,0))]


@model
def key_cup():
    white = K.material('ivory',(.82,.81,.78))
    cup = box('cup',(-21,-21,0),(21,21,49),white,2)
    K.cut(cup,box('inside',(-19,-19,3),(19,19,50),white))
    return [cup]


@model
def key_rack():
    white = K.material('white',(.89,.89,.91))
    rack = box('rack',(-30,-14,0),(68,14,35),white,1)
    for x,r in [(-11.5,4.95),(0,3.8),(11.5,3.15),(23,2.6),(34.5,2.05),(46,1.75),(57.5,1.45)]:
        K.cut(rack,K.move(turn('hole',[(0,3),(r,3),(r,36),(0,36)],white),m((x,0,0))))
    return [rack]


