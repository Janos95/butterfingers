"""HoloAssist camera, origin at front rim of lens."""
from models import kit as K
from models.kit import model


@model
def camera():
    resin = K.material('body', (.072, .075, .09), .55)
    rubber = K.material('grip', (.13, .13, .14), .85)
    metal = K.material('metal', (.57, .57, .59), .35)
    parts = [K.revolve('lens', [(0, 0), (.040, 0), (.040, .016), (.036, .016),
                                (.036, .082), (.038, .082), (.038, .095), (0, .095)], resin, 48)]
    def box(name, a, b, mat=resin, r=.0001):
        parts.append(K.box(name, [v/1000 for v in a], [v/1000 for v in b], mat, r, 2))
    box('shell', (-60,-40,95), (78,56,120), resin, .004)
    box('back', (-60,-40,120), (78,56,127), resin, .002)
    box('finder', (-22,55,99), (22,69,126), rubber, .003)
    box('sole', (-60,-40,127), (25,56,159), resin, .003)
    box('grip', (25,-40,127), (78,-15,159), rubber, .002)
    box('shoulder', (25,15,127), (78,56,159), resin, .002)
    box('edge', (72,-15,127), (78,15,159))
    box('divider', (25,-15,127), (32.85,15,159))
    box('wall', (35.15,-15,127), (38,15,159))
    for y in [-15,12.12]:
        box('guide', (32.85,y,127), (35.15,y+2.88,159))
    box('shoe', (33,-11,127.5), (35,11,129), metal)
    box('socket', (-5,-22,159), (5,-12,159.5), metal)
    box('door', (73,-16,159), (76,16,201), resin, .001)
    door = parts[-1]
    # Move the origin to the hinge at the outside of the battery compartment.
    K.move(door, (-.0745, 0, -.159))
    door.location = (.0745, 0, .159)
    return parts, dict(shoe=dict(joint='slide', axis=[0,0,1], limits=[-.001,.0045]),
                       door=dict(joint='hinge', axis=[0,1,0], limits=[-1.57,.12]))
