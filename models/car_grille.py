"""Assembly101 a26 toy car chassis, grille and driver."""
from models import kit as K


def ivory():
    return K.material('warm cream', (.94, .87, .68), .28)


@K.model
def car_chassis():
    m = ivory()
    parts = [K.box(n, K.mm(lo), K.mm(hi), m, .001, 2) for n, lo, hi in [
        ('spine', (-194, -17, 0), (-10, 17, 7)),
        ('step', (-129, -46, 0), (-71, 46, 7)),
        ('tail', (-204, -46, 0), (-194, 46, 14)),
        ('front', (-10, -46, 0), (10, 46, 7)),
    ]]
    for side in (-1, 1):
        y = .036*side
        parts.append(K.tube('locating pin', 0, .0038, .007, .014, m, 32, (0, y, 0)))
        for x in (-.157, -.045):
            # Half-round wheel wells either side of the frame, and outboard axles.
            parts.append(K.extrude('wheel arch', K.arc(x, .007, .027, 0, 180, 25),
                                   .017*side-.002, .017*side+.002, m, axes='xzy'))
            parts.append(K.tube('axle', .0033, .0056, 0, .026, m, 32, (x, .019*side, .013), (-90*side, 0, 0)))
    for x in (-.181, -.138, -.078, -.024):
        parts.append(K.tube('screw boss', .004, .0065, .007, .018, m, 32, (x, 0, 0)))
    return parts


@K.model
def grille():
    m = ivory()
    bar = K.box('bumper', (-.009, -.046, 0), (.010, .046, .009), m, .002, 2)
    parts = [bar]
    for y in (-.036, .036):
        K.cut(bar, K.tube('hole', 0, .0044, -.001, .010, m, 32, (0, y, 0)))
        parts.append(K.tube('lamp', 0, .007, -.007, .009, m, 32, (0, y, .016), (0, 90, 0)))
    parts.append(K.box('radiator', (-.010, -.014, .009), (.009, .014, .030), m, .0016, 2))
    for k in range(6):
        parts.append(K.box('rib', (.009, -.012, .011+.003*k), (.0105, .012, .012+.003*k), m, .0004, 2))
    tab = K.box('tab', (-.035, -.012, .012), (-.010, .012, .017), m, .0008, 2)
    K.cut(tab, K.tube('screw hole', 0, .0049, .010, .019, m, 32, (-.024, 0, 0)))
    return parts + [tab, K.tube('collar', .0071, .009, 0, .012, m, 32, (-.024, 0, 0))]


@K.model
def car_driver():
    m = K.material('teal', (.05, .28, .26))
    g = K.material('green', (.49, .65, .12))
    return [K.box('motor', (-.047, -.022, 0), (.040, .022, .038), m, .008, 2),
            K.box('handle', (-.046, -.080, .002), (-.017, -.022, .035), m, .005, 2),
            K.box('button', (-.017, -.041, .010), (-.011, -.026, .027), g, .002, 2),
            K.tube('chuck', 0, .014, 0, .024, g, 32, (.040, 0, .019), (0, 90, 0)),
            K.tube('bit', 0, .005, 0, .028, g, 32, (.064, 0, .019), (0, 90, 0))]


@K.model
def car_table():
    from models.room import lamps
    top = K.material('top', (.72, .72, .69))
    return [K.box('table', (-.600, -.800, -.050), (1.300, .800, 0), top)] + lamps([(-.3, -.25), (.65, .49), (1, -.25)], 1.5)
