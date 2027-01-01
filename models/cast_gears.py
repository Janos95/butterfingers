"""IMPACT bevel drive, rough mm dimensions. CC BY-NC-SA 4.0."""
from models import kit as K


def _turn(name, section, mat, y=0, z=0):
    return K.move(K.revolve(name, K.mm(section), mat, 48), K.mm((0, y, z)), (0, 90, 0))


@K.model
def cast_gear_case():
    iron = K.material('casting', (.048, .053, .06), .39, .52)
    cup = K.revolve('case', K.mm([(0, 0), (36, 0), (36, 58), (31, 58), (31, 10), (0, 10)]), iron)
    K.cut(cup, _turn('port', [(0, 24), (9, 24), (9, 39), (0, 39)], iron, z=36))
    return [cup, _turn('bearing', [(6.05, 29), (11, 29), (11, 61), (6.05, 61)], iron, z=36)]


@K.model
def bevel_gear():
    steel = K.material('blued steel', (.08, .09, .11), .29, .67)
    wheel = _turn('pinion', [(4.15, -6), (6, -6), (8, -2), (9, -2), (9, 6), (4.15, 6)], steel)
    teeth = [K.move(K.box(f'tooth{i}', (-.006, -.00071, .0056), (-.002, .00071, .00665), steel),
                    (.00238, 0, .00315), (0, -25, 0)) for i in range(12)]
    return [wheel] + [K.move(t, rot=(i*30, 0, 0)) for i, t in enumerate(teeth)]


@K.model
def fan_armature():
    steel, white = K.material('shaft', (.44, .45, .46), .31, .73), K.material('nylon', (.89, .88, .81))
    copper = K.material('windings', (.27, .105, .047), .4, .52)
    return [_turn('spindle', [(0, -11), (4, -11), (4, 6), (6, 6), (6, 160), (0, 160)], steel),
            _turn('fan', [(6, 61), (25, 61), (25, 64), (12, 64), (12, 72), (6, 72)], white),
            _turn('motor', [(6, 72), (16, 72), (16, 139), (10, 139), (10, 151), (6, 151)], copper),
            *[K.move(K.box(f'fin{i}', (.064, -.0007, .012), (.071, .0007, .025), white), rot=(i*30, 0, 0)) for i in range(12)]]
