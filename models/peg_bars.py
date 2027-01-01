"""Steel key stock and task board."""
from models import kit as K
from models.room import lamps
from sims.five_board_pegs.five_board_pegs import specs


def peg(i):
    w, h = K.mm(specs[i][:2])
    m = K.material('steel', (.54, .55, .57), .38, .51)
    return [K.box('key', (-w/2, -h/2, 0), (w/2, h/2, .050), m) if h else K.disc('pin', w/2, 0, .050, m, 12)]


@K.model
def wide_rectangular_peg():
    return peg(0)


@K.model
def narrow_rectangular_peg():
    return peg(1)


@K.model
def square_peg():
    return peg(2)


@K.model
def thick_round_peg():
    return peg(3)


@K.model
def thin_round_peg():
    return peg(4)


@K.model
def peg_board():
    white = K.material('plastic', (.94, .94, .90))
    grey = K.material('table', (.7, .71, .71))
    steel = K.material('steel', (.54, .55, .57), .38, .51)
    black = K.material('connector', (.095, .09, .08))
    panel = K.box('plate', (-.220, -.220, 0), (.220, .220, .015), white)
    racks = [K.box('prism rack', (.349, .048, .006), (.391, .155, .023), white),
             K.box('pin rack', (.436, -.194, .006), (.478, -.089, .023), white)]
    for i, spec in enumerate(specs):
        w, h, x, y, u, v = K.mm(spec)
        for part, a, b, c in ((panel, u, v, .0002), (racks[int(i >= 3)], x, y, .0007)):
            cut = (K.box('socket', (a-w/2-c, b-h/2-c, -.005), (a+w/2+c, b+h/2+c, .030), white)
                   if h else K.disc('socket', w/2+c, -.005, .030, white, 12, (a, b, 0)))
            K.cut(part, cut)
    K.cut(racks[0], K.box('empty', (.361, .062, 0), (.379, .074, .030), white))
    K.cut(racks[1], K.disc('empty', .009, 0, .030, white, 48, (.457, -.176, 0)))
    parts = [panel, *racks,
             K.box('bench', (-.650, -.470, -.030), (.840, .530, 0), grey),
             K.box('rack base', (.349, .048, 0), (.391, .155, .006), white),
             K.box('base', (.436, -.194, 0), (.478, -.089, .006), white),
             K.disc('last', .002, .023, .056, steel, 16, (.457, -.110, 0)),
             K.box('large key', (.062, -.090, .015), (.078, -.080, .050), steel),
             K.disc('large pin', .008, .015, .050, steel, 48, (.075, .146, 0)),
             K.box('socket', (-.018, -.124, .015), (.018, -.091, .108), black, .002, 2),
             K.box('connector', (-.034, .051, .015), (.034, .086, .067), grey, .001, 2),
             K.box('gears', (.133, -.085, .015), (.194, .057, .020), steel),
             K.box('plug', (-.110, .097, .015), (-.086, .114, .095), black)]
    for i in range(5):
        for y in (.064, .073):
            parts.append(K.disc('terminal', .0028, .067, .0672, black, 12, (.007*i-.014, y, 0)))
    for y, r in ((-.054, .029), (-.004, .020), (.027, .010)):
        parts.extend([K.disc('wheel', r, .020, .036, white, 32, (.164, y, 0)),
                      K.disc('hub', .005, .036, .040, steel, 16, (.164, y, 0))])
    for x, y in ((-.170, -.173), (-.192, .160), (-.095, -.014)):
        parts.append(K.disc('post', .008, .015, .049, steel, 48, (x, y, 0)))
    return parts + lamps([(-.3, -.3), (.44, .25)], 1.15)
