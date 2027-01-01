"""Printed game controller. Dimensions in mm."""
from models import kit as K


def _turned(name, x, y, prof, mat):
    return K.move(K.revolve(name, K.mm(prof), mat, 32), K.mm((x, y, 0)))


def _casing(top):
    c = K.material('graphite', (.145, .15, .165), .37)
    z, (a, h) = (12, (0, 12)) if top else (0, (2, 16))
    lid = K.box('face', K.mm((-56, -28, z)), K.mm((56, 28, z+2)), c)
    if top:
        K.cut(lid, K.tube('opening', 0, .016, .011, .015, c, 32, (-.030, 0, 0)))
    else:
        for x in range(-45, 46, 10):
            K.cut(lid, K.box('vent', K.mm((x-1.7, -16, -1)), K.mm((x+1.7, 16, 3)), c))
    out = [lid, K.box('front', K.mm((-56, -28, a)), K.mm((56, -26, h)), c),
           K.box('rear left', K.mm((-56, 26, a)), K.mm((22.7, 28, h)), c),
           K.box('rear right', K.mm((29.3, 26, a)), K.mm((56, 28, h)), c),
           K.box('port', K.mm((22.7, 26, 3.3 if top else a)), K.mm((29.3, 28, h if top else 12.7)), c)]
    for s in (-1, 1):
        out.append(K.box(f'side{s}', K.mm((s*55-1, -26, a)), K.mm((s*55+1, 26, h)), c))
        for t in (-1, 1):
            x, y, r = s*50, t*22, .00135 if top else .00185
            post = K.box(f'post{s}_{t}', K.mm((x-4, y-4, a)), K.mm((x+4, y+4, h)), c)
            for ob in ([post] if top else [post, lid]):
                K.cut(ob, K.tube('bore', 0, r, -.001, .017, c, 32, (x*.001, y*.001, 0)))
            out.append(post)
    return out, c


@K.model
def joystick_top():
    out, c = _casing(True)
    metal, red = K.material('nickel', (.74, .73, .69), .29), K.material('red', (.94, .12, .06))
    for s in (-1, 1):
        out += [_turned(f'trim{s}', 6+10*s, 15, [(0, 3), (5, 3), (5, 16), (3, 16), (3, 24), (0, 24)], metal),
                _turned(f'bezel{s}', 38, 11*s, [(0, 3), (6, 3), (6, 16), (7, 16), (7, 18), (0, 18)], c),
                _turned(f'key{s}', 38, 11*s, [(0, 18), (4, 18), (4, 20), (3, 21), (0, 21)], red)]
    return out


@K.model
def joystick_base():
    out, c = _casing(False)
    stick = [(0, 15), (8, 15), (5, 22), (4, 23), (4, 31), (10, 32), (11, 34), (11, 36), (9, 38), (0, 37)]
    return out + [K.box('pcb', (-.048, -.017, .003), (.045, .017, .005), K.material('board', (.06, .28, .47))),
                  K.box('gimbal', (-.042, -.012, .005), (-.018, .012, .015), c),
                  _turned('stick', -30, 0, stick, c)]
