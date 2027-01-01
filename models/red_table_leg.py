"""Red table leg, cross dowel and upturned tabletop. Dimensions estimated in metres."""
from math import sqrt
from models import kit as K
from models.metric_thread import tooth


def red():
    return K.material('vermilion lacquer', (.80, .105, .075), .33)


def drill(r, a, b, mat, xyz, rot=(0, 0, 0)):
    return K.move(K.revolve('bore', [(0, a), (r, a), (r, b), (0, b)], mat, 36), xyz, rot)


@K.model
def red_leg():
    m = red()
    h = .024*sqrt(2)
    leg = K.extrude('leg', [(0, -h), (h, 0), (0, h), (-h, 0)], 0, .42, m, .0007, 2)
    K.cut(leg, K.box('flat', (-.04, -.04, .365), (.04, -.017, .43), m))
    K.cut(leg, drill(.0065, .387, .43, m, (0, .006, 0)))
    K.cut(leg, drill(.00445, -.014, .04, m, (0, 0, .398), (90, 0, 0)))
    return [leg]


@K.model
def red_cross_dowel():
    # Thread axis is local Z. Barrel runs along local Y.
    m = K.material('zinc', (.71, .72, .74), .29, .72)
    p, play = .00125, .00018
    r = .004-3*sqrt(3)*p/16+play
    barrel = K.move(K.revolve('barrel', [(0, -.011), (.0057, -.011), (.006, -.0107),
                    (.006, .0107), (.0057, .011), (0, .011)], m, 36), rot=(-90, 0, 0))
    K.cut(barrel, drill(r+.25*p, -.01, .01, m, (0, 0, 0)))
    K.cut(barrel, K.box('slot', (-.00065, -.012, -.007), (.00065, -.010, .007), m))
    return [barrel, K.move(tooth(r, p, .0075, True, m, d=.008, play=play), (0, 0, -.00375))]


@K.model
def red_corner():
    m, wood = red(), K.material('backing', (.79, .64, .48))
    steel = K.material('plated', (.64, .67, .7), .3, .65)
    d = .33
    base = K.extrude('top', [(0, -.067), (d, d-.067), (0, 2*d-.067), (-d, d-.067)], 0, .017, wood, .002)
    parts = [base]
    for i in (-1, 1):
        for j in (-1, 1):
            rail = K.box('apron', (-.134, -.008, .017), (.134, .008, .062), m, .0007)
            parts.append(K.move(rail, (i*.155, .263+j*.155, 0), (0, 0, -45*i*j)))
    bracket = K.box('strap', (-.063, .019, .019), (.063, .021, .059), steel, .0005)
    K.cut(bracket, drill(.0056, -.03, 0, steel, (0, 0, .039), (90, 0, 0)))
    return parts+[bracket]
