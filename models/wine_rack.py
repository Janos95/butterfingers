"""Folding wood wine rack and empty, labelled bottles."""
from models import kit as K
from models.computer_and_scales import lamp


@K.model
def cellar_lattice():
    wood, end = K.material('teak', (.56, .31, .16), .46), K.material('teak_cut', (.66, .39, .2), .45)
    p = []
    for s in (-1, 1):
        for i in (-1, 0, 1):
            for side in (-1, 1):
                # Overlapping scissors in separate planes.
                length = 69*(2-i)*2**.5
                bar = K.box('slat', (0, -.004, -.006), (length*.001, .004, .006), wood, .00045, 2)
                p.append(K.move(bar, (s*i*.138, side*.066+s*.004, .0085), (0, -45 if s == 1 else -135, 0)))
    for j, xs in enumerate(((-2, 0, 2), (-3, -1, 1, 3), (-2, 0, 2), (-1, 1))):
        for x in xs:
            tie = K.box('rung', (-.0058, -.058, -.0058), (.0058, .058, .0058), end, .0006, 2)
            p.append(K.move(tie, (x*.069, 0, .0085+.069*j), (0, 45, 0)))
    return p


def _bottle(clear, dark):
    glass = K.material('bottle_glass'+str(clear), (.87, .94, .98) if clear else (.33, .34, .09), .18, clear=.72 if clear else .18)
    label = K.material('label'+str(dark), (.22, .12, .09) if dark else (.93, .86, .72), .57)
    foil = K.material('foil'+str(dark), (.73, .72, .68) if dark else (.13, .12, .1), .3, .4)
    gilt = K.material('trim', (.89, .67, .32), .3, .47)
    body = [(0, 0), (34, 0), (37, 3), (37, 174), (36, 182), (32, 190), (19, 201), (14, 208), (14, 294), (0, 294)]
    seal = [(14, 237), (14.4, 237), (14.4, 284), (15.8, 284), (15.8, 296), (0, 296), (0, 294), (14, 294)]
    return [K.revolve('bottle', K.mm(body), glass, 32),
            K.tube('label', .037, .0372, .038, .134, label, 32),
            *[K.tube('band', .0372, .0373, z*.001, (z+3)*.001, gilt, 32) for z in (42, 127)],
            K.revolve('seal', K.mm(seal), foil, 32)]


@K.model
def cellar_olive():
    return _bottle(False, True)


@K.model
def cellar_moss():
    return _bottle(False, False)


@K.model
def cellar_clear():
    return _bottle(True, False)


@K.model
def cellar_bench():
    cloth, wall = K.material('flax', (.91, .89, .83), .8), K.material('wall_wh', (.8, .8, .78), .75)
    edge = K.material('binding', (.42, .51, .47), .7)
    return [lamp(), K.box('table', (-.58, -.148, -.035), (.58, .51, 0), cloth, .003, 2),
            K.box('board', (-.226, .142, 0), (.226, .328, .058), K.material('butcher', (.71, .52, .32), .55), .003, 2),
            K.box('trim', (-.58, -.149, -.026), (.58, -.148, -.007), edge),
            K.box('wall', (-1.2, .516, -.9), (1.2, .54, 1.2), wall)]
