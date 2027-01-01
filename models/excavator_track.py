"""Assembly101 yellow toy excavator. Dimensions in mm."""
from math import cos, pi, sin

from models import kit as K


def _cyl(name, x, y, r, a, b, mat):
    return K.move(K.revolve(name, K.mm([(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)]), mat, 48), K.mm((x, y, 0)))


def _paint():
    return (K.material('tread', (.047, .046, .051), .63), K.material('yellow', (.96, .51, .015), .39),
            K.material('frame', (.105, .101, .102), .5), K.material('red', (.71, .029, .025), .42))


def _crawler():
    black, yellow, grey, _ = _paint()
    arc = [(23*cos(i*pi/24), 32+23*sin(i*pi/24)) for i in range(25)]
    belt = K.extrude('belt', K.mm(arc+[(-x, -y) for x, y in arc]), .004, .022, black)
    rings = []
    for y in (-32, 32):
        K.cut(belt, _cyl('bore', 0, y, 5.5, 3, 23, black))
        K.cut(belt, _cyl('seat', 0, y, 7.55, 3, 6, black))
        rings += [K.tube('wheel', .00755, .021, 0, .004, yellow, 48, (0, y*.001, 0)),
                  K.tube('rim', .009, .017, .022, .023, grey, 48, (0, y*.001, 0))]
    K.cut(belt, _cyl('centre', 0, 0, 4, 3, 23, black))
    for x in (-24, 23):
        for y in range(-30, 31, 6):
            rings.append(K.box('rib', K.mm((x, y-1.5, 5)), K.mm((x+1, y+1.5, 21)), grey))
    return [belt, *rings]


@K.model
def excavator_track():
    return _crawler()


@K.model
def excavator():
    black, yellow, grey, red = _paint()
    parts = [K.move(ob, (0, 0, .023), (180, 0, 0)) for ob in _crawler()]
    boxes = (('axles', (-21, -54, 23), (25, 54, 87), grey), ('motor', (25, -63, 15), (45, 67, 95), yellow),
             ('counterweight', (45, -62, 17), (78, 1, 93), yellow), ('grille', (53, -64, 26), (72, -62, 84), black),
             ('cab', (45, 2, 20), (90, 47, 90), yellow), ('glass', (54, 5, 18), (87, 45, 92), black),
             ('roof', (90, 0, 18), (95, 49, 92), yellow), ('boom', (32, 64, 43), (53, 141, 67), grey),
             ('stick', (-29, 120, 44), (32, 140, 66), black), ('bucket', (-55, 95, 25), (-29, 142, 85), grey))
    parts += [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in boxes] + [_cyl('pin', 42, 130, 7, 67, 71, red)]
    for y in (-32, 32):
        parts.append(K.tube('boss', .0047, .007, .087, .092, red, 40, (0, y*.001, 0)))
    return parts


@K.model
def spare_track_bolt():
    red = _paint()[-1]
    return [K.move(K.revolve('bolt', [(0, -.019), (.0045, -.019), (.0045, .012), (.008, .012), (.008, .019), (0, .019)], red, 24), rot=(90, 0, 0))]
