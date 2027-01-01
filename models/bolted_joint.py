"""Printed flange pair from GIM Industrial Assembly."""
from math import cos, pi, sin
from models import kit as K
from models.room import lamps


def plate(m, dark):
    p = K.disc('rim', .045, -.009 if dark else 0, 0 if dark else .008, m, 96)
    if dark:
        K.cut(p, K.disc('bore', .022, -.016, .016, m, 80))
    bolts = []
    for j in range(6):
        a = pi*j/3
        at = (.034*cos(a), .034*sin(a), 0)
        if dark or j % 2 == 0:
            K.cut(p, K.disc('bore', .0058, -.020, .020, m, 40, at))
        else:
            bolts.extend([K.disc('bolt', .005, -.015, .0002, m, 40, at),
                          K.disc('head', .0087, .008, .017, m, 6, at)])
    return [p] + bolts


@K.model
def flange_cap():
    white = K.material('pla', (.94, .935, .91), .57)
    prof = [(0, -10), (21, -10), (21, 8), (24, 8), (24, 29)]
    prof.extend((24*cos(pi*k/24), 29+17*sin(pi*k/24)) for k in range(1, 13))
    return plate(white, False) + [K.revolve('boss', K.mm(prof), white, 72)]


@K.model
def flange_receiver():
    dark = K.material('black filament', (.11, .098, .091), .55)
    white = K.material('mount', (.85, .84, .80))
    return plate(dark, True) + [K.tube('pipe', .022, .026, -.078, -.009, white, 64)]


@K.model
def flange_table():
    white = K.material('wall', (.84, .84, .82))
    alu = K.material('extrusion', (.61, .63, .63), .42, .45)
    green = K.material('block', (.08, .55, .34))
    parts = [K.box(n, K.mm(lo), K.mm(hi), m, r*.001, 2) for n, lo, hi, m, r in [
        ('table', (-650, -550, -30), (670, 430, 0), white, 0),
        ('wall', (-650, 430, 0), (690, 450, 900), white, 0),
        ('panel', (340, -420, 0), (360, 430, 780), white, 0),
        ('rail', (-210, 162, 0), (340, 192, 30), alu, 0),
        ('channel', (-210, 173, 30), (340, 181, 30.4), white, 0),
        ('cross', (-210, 192, 0), (-180, 430, 30), alu, 0),
        ('plate', (-140, 145, 31), (-78, 207, 42), green, 2),
        ('stand', (60, 142, 31), (130, 213, 46), white, 1),
        ('block', (72, 157, 46), (118, 196, 80), white, 0),
    ]]
    for x in (-.131, -.087):
        for y in (.154, .198):
            parts.append(K.disc('screw', .005, .042, .043, alu, 16, (x, y, 0)))
    return parts + lamps([(-.35, -.23), (.24, -.39)], 1.06)
