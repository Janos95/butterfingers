"""Toy tool bench, mm. Z is up the double-ended driver."""
from math import cos, pi, sin

from models import kit as K


def _cyl(name, x, y, r, a, b, mat):
    return K.move(K.revolve(name, K.mm([(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)]), mat, 48), K.mm((x, y, 0)))


def _cross(a, b, h, z, mat):
    pts = [(-a, -b), (-b, -b), (-b, -a), (b, -a), (b, -b), (a, -b), (a, b), (b, b), (b, a), (-b, a), (-b, b), (-a, b)]
    return K.extrude('cross', K.mm(pts), h*.001, z*.001, mat)


@K.model
def trestle_screwdriver():
    grey, end = K.material('slate', (.28, .29, .34), .42), K.material('bit', (.16, .17, .21), .42)
    socket = K.revolve('socket', [(0, 0), (.012, 0), (.012, .017), (.009, .017), (.009, .007), (0, .007)], grey, 24)
    return [_cross(6, 1.7, 0, 10, end), _cyl('shoulder', 0, 0, 6.8, 10, 16, end), _cyl('shaft', 0, 0, 5, 16, 80, grey),
            K.extrude('flat', K.mm([(-5, 80), (5, 80), (6.8, 95), (-6.8, 95)]), -.0015, .0015, grey, axes='xzy'),
            K.box('arm', (-.006, 0, .042), (.006, .055, .054), grey),
            K.move(socket, (0, .055, .048), (-90, 0, 0))]


@K.model
def trestle():
    red, dark = K.material('red', (.64, .063, .051), .58), K.material('black', (.039, .04, .048), .45)
    top = K.box('top', (-.069, -.028, .075), (.069, .028, .082), red)
    K.cut(top, _cyl('hole', -32, 0, 6.5, 74, 83, red))
    parts = [top]
    for x in (-65, 59):
        for s in (-1, 1):
            pts = K.mm([(s*y, z) for y, z in ((15, 75), (22, 75), (42, 0), (35, 0))])
            parts.append(K.extrude('leg', pts, x*.001, (x+6)*.001, red, axes='yzx'))
        parts.append(K.box('brace', K.mm((x, -32, 23)), K.mm((x+6, 32, 30)), red))
    for x, a in ((0, 0), (32, .23)):
        loop = [(.011*cos(a+i*pi/3), .011*sin(a+i*pi/3)) for i in range(6)]
        head = K.extrude('screw', loop, .082, .094, dark)
        K.cut(head, _cross(6.45, 2.1, 85.5, 95, dark))
        parts.append(K.move(head, (x*.001, 0, 0)))
    return parts
