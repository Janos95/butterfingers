"""Stamped compressor strip and two-prong file. Dimensions in metres."""
from models import kit as K


def brass():
    return K.material('yellow_zinc', (.84, .71, .39), .31, .72)


@K.model
def compressor_strip():
    m = brass()
    # A thin web with turned-up edges, a slot and two embossed ribs at either end.
    web = K.extrude('web', K.rounded_rect((-.009, -.079), (.009, .079), .004, 5), 0, .0012, m)
    for s in (-1, 1):
        y = s*.040
        slot = K.rounded_rect((-.0045, y-.0035), (.0045, y+.0035), .002, 4)
        K.cut(web, K.extrude('slot', slot, -.002, .004, m))
    K.bevel(web, .00018, 2)
    parts = [web]
    for s in (-1, 1):
        x = .0084*s
        parts.append(K.box('rim', (x-.0006, -.074, .0012), (x+.0006, .074, .0045), m, .00032, 2))
        for t in (-1, 1):
            x = .0056*t
            y = .060*s
            parts.append(K.box('rib', (x-.0008, y-.012, .0012), (x+.0008, y+.012, .003), m, .0007, 3))
    return parts


@K.model
def red_prong_file():
    red = K.material('scarlet', (.76, .09, .07), .52)
    paper = K.material('ivory', (.96, .95, .92), .8)
    m = brass()
    parts = [K.extrude('file', K.rounded_rect((-.264, -.162), (.204, .162), .008), 0, .0015, red),
             K.box('fold', (-.036, -.161, .0015), (-.032, .161, .0022), red, .0003),
             K.box('pages', (-.017, -.1485, .0015), (.193, .1485, .0055), paper, .0005),
             K.box('backplate', (-.088, -.051, .0015), (-.071, .051, .003), m, .0007)]
    joints = {}
    for name, s in [('near', -1), ('far', 1)]:
        y = .040*s
        parts.append(K.box('spare', (-.121, y-.001, .003), (-.077, y+.001, .0037), m, .00025))
        parts.append(K.box('root', (-.002, y-.00045, .0055), (.002, y+.00045, .008), m))
        tab = K.extrude(name, K.rounded_rect((-.002, 0), (.002, .073), .0013, 4),
                        -.00045, .00045, m, axes='xzy')
        tab.location = (0, y, .008)
        parts.append(tab)
        joints[name] = dict(joint='hinge', axis=[-s, 0, 0], limits=[-1.6, 1.6])
    return parts, joints
