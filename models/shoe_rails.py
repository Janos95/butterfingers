"""Single-tier shoe rack and assembly bench. Dimensions in mm."""
from models import kit as K
from models.computer_and_scales import lamp


def _palette():
    return [K.material('shoe_'+n, c, .36, m) for n, c, m in (
        ('black', (.12, .135, .16), 0), ('steel', (.73, .76, .79), .59), ('foot', (.21, .22, .245), 0),
        ('birch', (.76, .51, .32), 0), ('white', (.9, .89, .86), 0), ('mint', (.64, .78, .69), 0))]


@K.model
def shoe_rail():
    prof = [(5.8, -175), (6.24, -175), (6.5, -174.6), (6.5, 174.6), (6.24, 175), (5.8, 175)]
    return [K.move(K.revolve('steel', K.mm(prof), _palette()[1], 24), rot=(0, 90, 0))]


@K.model
def shoe_side():
    b, m, f, *_ = _palette()
    prof = K.mm([(0, -19), (13, -19), (13, 18), (12, 19), (8.4, 19), (6.66, 15.7), (6.66, -16), (0, -16)])
    p = [K.move(K.revolve('socket', prof, b, 24), (0, y*.001, .106), (0, 90, 0)) for y in (-108, -36, 36, 108)]
    p += [K.box('bridge', K.mm((-19, y-24, 94)), K.mm((19, y+24, 118)), b, .001, 2) for y in (-72, 0, 72)]
    for y in (-133, 133):
        at = (0, y*.001, 0)
        p += [K.box('elbow', K.mm((-19, y-13, 92)), K.mm((19, y+13, 119)), b, .002, 2),
              K.disc('leg', .0065, .005, .092, m, 48, at),
              K.disc('cuff', .010, .079, .092, b, 48, at, bevel=.0006, segments=2),
              K.disc('foot', .009, 0, .007, f, 48, at, bevel=.0006, segments=2)]
    return p


@K.model
def shoe_worktop():
    b, _, _, w, c, a = _palette()
    p = [lamp(), K.box('top', (-.438, -.49, -.031), (.438, .49, 0), c, .003, 2),
         K.box('return', (-.85, .49, -.04), (.85, .72, 0), w, .002, 2),
         K.box('back', (-1.2, .72, -.8), (1.2, .745, 1.3), a)]
    for y in (-261, -187, 187, 261):
        for x in (-73, 197):
            p.append(K.box('rest', K.mm((x-11, y-15, 0)), K.mm((x+11, y+15, 12)), w, .0006, 2))
            for s in (-1, 1):
                p.append(K.box('stop', K.mm((x-11, y+s*10-3.2, 12)), K.mm((x+11, y+s*10+3.2, 19)), w, .0004, 2))
    for x in (-360, 0, 360):
        p += [K.box('drawer', K.mm((x-176, 535, 0)), K.mm((x+176, 716, 152)), w, .003, 2),
              K.box('front', K.mm((x-163, 527, 10)), K.mm((x+163, 535, 141)), c, .001, 2),
              K.box('pull', K.mm((x-36, 516, 85)), K.mm((x+36, 527, 96)), b, .001, 2)]
    return p
