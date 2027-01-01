"""Folding basket stand, lying on one end of its handle. Dimensions in metres."""
from math import pi

from models import kit as K
from models.metric_thread import hexagon, metric_nut, metric_stud


def head():
    black = K.material('black oxide', (.22, .22, .23), .38, .45)
    cap = K.revolve('cap', [(0, -.007), (.0059, -.007), (.0066, -.0064),
                           (.0066, -.001), (.0076, -.001), (.0076, 0), (0, 0)], black, 36)
    return K.cut(cap, K.extrude('socket', hexagon(.0041), -.008, -.003, black))


@K.model
def rack_screw():
    return [head(), *metric_stud(length=.012)]


def frame(name, z, angle, paint):
    # Two pierced flat arms joined by a strap across the far end.
    parts = []
    for h in (z, .180-z-.00145):
        arm = K.extrude('arm', K.rounded_rect((-.30, -.0075), (.008, .0075), .003, 4),
                        h, h+.00145, paint)
        for x, r in [(0, .00365), (-.06, .0027), (-.236, .0027)]:
            bore = K.revolve('punch', [(0, h-.001), (r, h-.001), (r, h+.003), (0, h+.003)], paint, 24)
            K.cut(arm, K.move(bore, (x, 0, 0)))
        parts.append(arm)
    parts.append(K.box('strap', (-.30, -.0075, z+.00145), (-.29855, .0075, .180-z-.00145), paint))
    return K.move(K.group(name, parts), rot=(0, 0, angle))


@K.model
def basket_stand():
    wood = K.material('beech', (.83, .62, .42), .52)
    paint = K.material('powder coat', (.12, .125, .14), .44, .28)
    grip = K.revolve('handle', [(0, 0), (.009, 0), (.010, .001), (.010, .179),
                                (.009, .180), (.006, .180), (.006, .164), (0, .164)], wood, 40)
    insert = [K.move(part, (0, 0, .180), (180, 0, 0)) for part in metric_nut(height=.014)]
    bolt = K.move(head(), (0, 0, -.003))
    pin = K.revolve('pin', [(0, -.003), (.003, -.003), (.003, 0), (0, 0)], paint, 24)
    parts = [grip, bolt, pin, *insert, frame('outer', -.003, 12, paint), frame('inner', -.0015, -12, paint)]
    joints = {k: dict(joint='hinge', axis=[0., 0., 1.], limits=[-pi, pi], q0=0.) for k in ('inner', 'outer')}
    return parts, joints
