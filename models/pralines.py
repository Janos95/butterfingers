"""Miniature confectionery assortment. Dimensions in mm."""
from math import cos, pi, sin

from models import kit as K
from models.computer_and_scales import lamp


def _colors():
    return [K.material('bonbon_'+n, c, .37, m) for n, c, m in (
        ('ink', (.08, .22, .40), .38), ('brass', (.98, .72, .31), .58), ('tray', (.30, .16, .09), .22),
        ('dark', (.22, .09, .055), 0), ('milk', (.55, .27, .13), 0), ('cream', (1, .89, .68), 0),
        ('pink', (.85, .33, .38), 0), ('leaf', (.39, .53, .35), 0), ('worktop', (.89, .88, .84), 0))]


def _ring(r, t, h, c):
    return [p for s in (-1, 1) for p in (
        K.box('side', K.mm((s*(r-t/2)-t/2, -r, 0)), K.mm((s*(r-t/2)+t/2, r, h)), c, .00028, 2),
        K.box('end', K.mm((t-r, s*(r-t/2)-t/2, 0)), K.mm((r-t, s*(r-t/2)+t/2, h)), c, .00028, 2))]


@K.model
def praline_tin():
    blue, _, tray, *_ = _colors()
    p = [K.box('shell', (-.0367, -.0367, 0), (.0367, .0367, .002), blue, .00055, 2),
         K.box('liner', (-.035, -.035, .002), (.035, .035, .004), tray), *_ring(36.7, 1.7, 21, blue)]
    for t in (-17.6, 0, 17.6):
        p.append(K.box('rib', K.mm((t-.65, -35, 4)), K.mm((t+.65, 35, 12)), tray, .00029, 2))
        for y in (-26.4, -8.8, 8.8, 26.4):
            p.append(K.box('rib', K.mm((y-8.15, t-.65, 4)), K.mm((y+8.15, t+.65, 12)), tray, .00029, 2))
    return p


@K.model
def praline_cover():
    blue, gold, *_ = _colors()
    return [*_ring(39, 1.15, 13, blue), K.box('lid', (-.039, -.039, .013), (.039, .039, .0144), blue, .00055, 2),
            K.disc('seal', .014, .0144, .01452, gold, 48), K.disc('field', .0128, .01452, .01464, blue, 48),
            *[K.disc('petal', .0027, .01464, .01479, gold, 48, (.006*cos(i*pi/3), .006*sin(i*pi/3), 0)) for i in range(6)],
            K.disc('heart', .002, .01464, .01479, gold, 48)]


def _cream(i):
    _, g, _, d, m, w, p, *_ = _colors()
    c, accent = ((m, w), (d, m), (g, d), (w, p), (m, d), (d, w))[i]
    if i in (3, 4):
        return [K.disc('round', .0076, 0, .012, c, 48, bevel=.0009, segments=2),
                K.disc('button', .005, .012, .013, accent, 48, bevel=.00042, segments=2),
                K.disc('truffle', .003, .013, .014, c, 48, bevel=.00042, segments=2)]
    a = [K.box('ganache', (-.007, -.0076, 0), (.007, .0076, .012), c, .001, 2)]
    if i in (0, 5):
        return a + [K.box('stripe', K.mm((-5, y-.65, 12)), K.mm((5, y+.65, 13)), accent, .00044, 2) for y in (-3, 0, 3)]
    return a + [K.box('square', (-.0047, -.005, .012), (.0047, .005, .013), accent, .00048, 2),
                K.box('centre', (-.0034, -.0037, .013), (.0034, .0037, .0137), c, .00032, 2)]


@K.model
def praline_milk():
    return _cream(0)


@K.model
def praline_dark():
    return _cream(1)


@K.model
def praline_foil():
    return _cream(2)


@K.model
def praline_berry():
    return _cream(3)


@K.model
def praline_nut():
    return _cream(4)


@K.model
def praline_stripe():
    return _cream(5)


@K.model
def praline_table():
    _, g, _, _, _, w, p, l, e = _colors()
    parts = [lamp(), K.box('desk', (-.65, -.42, -.035), (.65, .42, 0), e, .003, 2),
             K.box('back', (-1.2, .46, -.8), (1.2, .47, 1.3), e),
             K.box('mat', (-.126, .027, 0), (.126, .134, .001), w, .0004, 2)]
    for y in (37, 124):
        for x in range(-112, 115, 28):
            parts += [K.disc('leaf', .003, .001, .0011, l, 48, K.mm((x+8, y+2, 0))),
                      K.disc('leaf', .003, .001, .0011, l, 48, K.mm((x-7, y-2, 0))),
                      *[K.disc('rose', .003, .001, .0011, p, 48, K.mm((x+3.5*cos(i*1.257), y+3.5*sin(i*1.257), 0))) for i in range(5)],
                      K.disc('pollen', .002, .0011, .0012, g, 48, K.mm((x, y, 0)))]
    return parts
