"""Wheelless backhoe, bucket and uninstalled parts. Dimensions in mm."""
import numpy as np

from models import kit as K


def _side(name, p, x0, x1, m):
    return K.extrude(name, np.array(p)*.001, x0*.001, x1*.001, m, axes='yzx')


def _disc(name, y, z, r, x0, x1, m):
    return _side(name, np.array(K.circle(r, 32))+[y, z], x0, x1, m)


def _eye(name, y, z, x0, x1, m):
    p = _disc(name, y, z, 7.2, x0, x1, m)
    K.cut(p, _disc('bore', y, z, 3.35, x0-1, x1+1, m))
    return p


def _colours():
    return K.material('yellow', (.98, .65, .05), .43), K.material('charcoal', (.095, .085, .11)), K.material('grey', (.47, .47, .5))


@K.model
def backhoe_scoop():
    """Axis through lug is local X; open edge faces -y."""
    yellow = _colours()[0]
    p = [(-19, 16), (8, 16), (15, 20), (19, 28), (19, 47), (-19, 47), (-19, 44), (16, 44), (16, 29), (13, 22), (7, 19), (-19, 19)]
    cheeks = p[:6]
    parts = [_side('shell', p, -31, 31, yellow), _side('left', cheeks, -34, -31, yellow), _side('right', cheeks, 31, 34, yellow)]
    for x in (-22, -7, 7, 22):
        parts += [K.box('rib', K.mm((x-1, 19, 28)), K.mm((x+1, 21, 47)), yellow),
                  K.box('tooth', K.mm((x-3, -23, 16)), K.mm((x+3, -19, 19)), yellow)]
    lug = _eye('lug', 0, 0, -3.8, 3.8, yellow)
    K.join(lug, K.box('neck', (-.0038, -.005, .004), (.0038, .005, .016), yellow))
    return parts + [lug]


@K.model
def backhoe():
    """Root axis at (0, 0, 56 mm); elbow tightened before this step."""
    y, k, g = _colours()
    pieces = [K.box('frame', (-.024, -.020, 0), (.024, .128, .017), k, .002, 2),
              K.box('hood', (-.030, -.024, .017), (.030, .039, .043), y, .004, 2),
              K.box('step', (-.029, .039, .017), (.029, .105, .025), g, .001, 2)]
    for s in (-1, 1):
        a, b = sorted((s*8, s*16))
        pieces.append(K.box('support', K.mm((a, -12, 43)), K.mm((b, 12, 62)), y, .002, 2))
    pieces.append(_disc('bolt', 0, 56, 4, -19, 19, g))
    arm = [_side('arm', [(-6, 52), (7, 58), (-51, 106), (-57, 128), (-71, 128), (-64, 98)], -7, 7, k)]
    for x0, x1 in ((-11, -4.25), (4.25, 11)):
        ear = _eye('ear', -64, 143, x0, x1, k)
        K.join(ear, K.box('fork', K.mm((x0, -69, 127)), K.mm((x1, -59, 139)), k))
        arm.append(ear)
    arm.append(K.box('root', (-.011, -.071, .124), (.011, -.057, .130), k))
    boom = K.move(K.group('boom', arm), (0, 0, -.056))
    return pieces + [boom], dict(boom=K.hinged(boom, (0, 0, .056), (-.6, .65), 0., (1, 0, 0)))


@K.model
def backhoe_cab():
    y, k, _ = _colours()
    return [K.box('base', (-.028, -.027, 0), (.028, .027, .007), y, .002, 2),
            K.box('canopy', (-.023, -.020, .007), (.023, .020, .039), k, .005, 2)]


@K.model
def backhoe_tire():
    y, k, _ = _colours()
    rim = K.revolve('tire', [(.014, 0), (.021, 0), (.023, .002), (.023, .016), (.021, .018), (.014, .018)], k, 32)
    hub = K.tube('hub', .0035, .014, .001, .017, y, 32)
    return [rim, hub]


@K.model
def digger_pin():
    g = _colours()[2]
    return [_disc('head', 0, 0, 5.3, -15, -12, g), _disc('shaft', 0, 0, 3, -12, 16, g)]
