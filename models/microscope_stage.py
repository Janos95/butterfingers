"""Microscope and accessories. Local dimensions in mm."""
from models import kit as K


def _cyl(name, x, y, r, a, b, mat):
    prof = K.mm([(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)])
    return K.move(K.revolve(name, prof, mat, 48), K.mm((x, y, 0)))


def _metals():
    return (K.material('satin', (.58, .59, .56), .39, .65),
            K.material('bronze', (.44, .18, .095), .43, .55),
            K.material('gunmetal', (.12, .13, .14), .4, .65))


@K.model
def microscope_carousel():
    alu, bronze, dark = _metals()
    parts = [_cyl('plate', 0, 0, 25, 6, 15, alu)]
    for s in (-1, 1):
        pts = K.mm([(s*x, z) for x, z in ((7.15, 0), (16, 0), (16, 6), (10.15, 6))])
        parts.append(K.extrude('shoe', pts, -.012, .012, bronze, axes='xzy'))
    for x, y in ((0, 0), (0, 16), (0, -16), (14, 0), (-14, 0)):
        parts += [_cyl('post', x, y, 2, 15, 18, dark), _cyl('stub', x, y, 6, 18, 20, alu)]
    return parts


@K.model
def microscope_stage():
    alu, bronze, dark = _metals()
    enamel = K.material('enamel', (.85, .83, .76), .6)
    top = (('base', (-58, -129, 0), (59, 98, 19), alu), ('slide', (-47, -86, 19), (47, 57, 40), dark),
           ('motor', (-39, -85, 40), (39, 33, 85), alu), ('tilt', (-24, -34, 85), (24, 27, 136), bronze))
    frame = (('stop', (-14, 12, 150), (14, 16, 155), bronze), ('door', (-145, -153, 0), (145, -129, 305), enamel),
             ('left', (-250, 98, 0), (-119, 375, 390), enamel), ('right', (119, 98, 0), (250, 375, 390), enamel),
             ('lintel', (-119, 98, 298), (119, 375, 390), enamel), ('sill', (-119, 98, 0), (119, 375, 10), enamel),
             ('back', (-119, 365, 10), (119, 375, 298), dark))
    return ([K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in top]
            + [_cyl('turntable', 0, 0, 29, 136, 146, dark), _cyl('bed', 0, 0, 25, 146, 150, alu),
               K.extrude('key', K.mm([(-7, 150), (7, 150), (9.9, 155.8), (-9.9, 155.8)]), -.008, .012, dark, axes='xzy')]
            + [K.box(n, K.mm(lo), K.mm(hi), m) for n, lo, hi, m in frame])
