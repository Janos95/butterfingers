"""Nested cookware on the kitchen worktop. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import lamp, palette


def _pan(r, h, mat):
    black, steel, _, gold, _, _ = palette()
    prof = [(0, 0), (r-22, 0), (r-14, 3), (r-7, 10), (r, h-17), (r, h),
            (r-3, h), (r-3, h-17), (r-10, 12), (r-16, 6), (r-22, 4), (0, 4)]
    return [K.revolve('bowl', K.mm(prof), mat, 64),
            K.tube('rim', (r-3)*.001, r*.001, h*.001, (h+.5)*.001, steel, 64),
            K.box('collar', K.mm((-11, -r-25, h-16)), K.mm((11, -r+2, h)), gold, .003, 2),
            K.box('handle', K.mm((-14, -r-141, h-16)), K.mm((14, -r-16, h+3)), black, .007, 2),
            K.disc('stud', .004, (h+3)*.001, (h+3.6)*.001, steel, 48, (0, (-r-32)*.001, 0))]


@K.model
def copper_skillet():
    return _pan(120, 46, K.material('ceramic', (.82, .84, .79), .38))


@K.model
def graphite_skillet():
    return _pan(105, 43, K.material('nonstick', (.052, .048, .053), .56))


@K.model
def egg_skillet():
    return _pan(80, 38, K.material('porcelain', (.88, .86, .79), .35))


def _mitt(w, l, mat, hem):
    return [K.box('fold', K.mm((-w, -l, 0)), K.mm((w, l, 16)), mat, .004, 2),
            *[K.box('stripe', K.mm((-w-.2, y, 5)), K.mm((-w, y+2, 11)), hem, .00008, 2)
              for y in (-l+7, -l+12, l-14, l-9)]]


@K.model
def navy_mitt():
    return _mitt(33, 74, K.material('indigo', (.021, .057, .38), .87), palette()[2])


@K.model
def oatmeal_mitt():
    return _mitt(31, 62, K.material('linen', (.74, .63, .48), .87), palette()[3])


@K.model
def nesting_kitchen():
    _, steel, _, _, white, _ = palette()
    stone, tile = K.material('sandstone', (.43, .39, .34), .61), K.material('tile', (.49, .63, .68), .28)
    return [lamp(), K.box('counter', (-.428, -.43, -.034), (.428, .43, 0), stone, .005, 2),
            K.box('floor', (-1.5, -1.5, -.825), (1.5, 1.3, -.79), stone),
            K.box('wall', (-1.1, .51, -.8), (1.1, .54, 1.5), white),
            *[K.box('tile', K.mm((x, 500, z)), K.mm((x+146, 510, z+97)), tile, .001, 2)
              for x in range(-750, 750, 150) for z in range(0, 400, 100)],
            K.box('drawer', (-.41, -.424, -.182), (.41, .375, -.035), white, .005, 2),
            K.box('pull', (-.095, -.443, -.097), (.095, -.424, -.084), steel, .004, 2),
            *[K.box('door', K.mm((x, -424, -790)), K.mm((x+406, 375, -185)), white, .005, 2) for x in (-410, 2)],
            *[K.box('knob', K.mm((x, -448, -238)), K.mm((x+24, -424, -214)), steel, .009, 2) for x in (-63, 39)]]
