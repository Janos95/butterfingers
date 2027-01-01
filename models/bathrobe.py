"""Bathrobe and rack."""
from models import kit as K


@K.model
def water_bottle_for_robe():
    pet = K.material('pet', (.87, .96, 1), .23, clear=.97)
    cap = K.material('cap', (.95, .95, .92))
    body = [(0, 0), (28, 0), (33, 6)]
    for h in range(10, 145, 10):
        body.extend([(33, h), (31.5, h+2), (33, h+4)])
    body.extend([(32, 151), (28, 163), (14, 177), (14, 189)])
    inside = [(r-.35, h) for r, h in body[-1:1:-1]]
    return [K.revolve('bottle', K.mm(body+inside+[(27, 1), (0, 1)]), pet, 32),
            K.revolve('cap', K.mm([(0, 189), (14, 189), (14, 179), (15, 179),
                                   (15, 183), (15, 187), (15, 190), (0, 190)]), cap, 32)]


@K.model
def bathrobe_rack():
    chrome = K.material('rail', (.68, .68, .69), .29, .8)
    fleece = K.material('plush', (.21, .28, .41), .96)
    parts = [K.tube('bar', 0, .013, 0, .640, chrome, 24, (0, -.320, .384), (-90, 0, 0)),
             K.tube('upright', 0, .012, 0, 1.170, chrome, 24, (0, .267, -.786)),
             K.box('back', (.070, -.182, -.510), (.078, .182, .384), fleece, .003)]
    for y in (-.151, .151):
        parts.append(K.tube('sleeve', .044, .050, 0, .660, fleece, 32, (.009, y, -.290)))
    return parts


@K.model
def low_desk():
    from models.room import lamps
    m = K.material('laminate', (.17, .16, .15))
    return [K.box('desk', (-.100, -.670, -.032), (.730, .030, 0), m),
            K.box('wall', (.940, -1.500, -.800), (.980, 1.500, 1.500), m),
            K.box('floor', (-1.000, -1.500, -.820), (.980, 1.500, -.786), m),
            *lamps([(-.2, .21), (.17, .1), (.65, -.2)], 1.27)]
