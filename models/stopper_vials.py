"""TacVerse vial vise. Dimensions estimated in mm from episode 20."""
from math import cos, sin, radians
from models import kit as K


def turn(name, rz, mat, sides=32):
    return K.revolve(name, [(r*.001, z*.001) for r, z in rz], mat, sides)


@K.model
def vial_stop():
    gum = K.material('butyl', (.085, .082, .09), .68)
    parts = [turn('plug', [(0, 0), (6.1, 0), (7.45, 2), (7.45, 15),
                           (12.5, 15), (13, 15.5), (13, 18), (13, 21.5),
                           (12.5, 22), (9, 22), (8.5, 21.7), (0, 21.7)], gum)]
    # Two opposing sectors of the sealing bead can give radially.
    joints = {}
    for s, name in ((-1, 'near'), (1, 'far')):
        loops = []
        for r, z in ((7.25, 8), (8.7, 11), (8.7, 12), (7.25, 14)):
            angles = [radians(a) for a in range(-36, 37, 9)]
            loops.append([(.001*r*sin(a), .001*s*r*cos(a), .001*z) for a in angles]
                         + [(.001*x, .004*s, .001*z) for x in (3, -3)])
        parts.append(K.loft(name, loops, gum))
        joints[name] = dict(joint='slide', axis=[0, -s, 0], limits=[0, .0016])
    return parts, joints


@K.model
def vial_vise():
    iron = K.material('enamel', (.032, .054, .061), .42, .28)
    steel = K.material('vise_steel', (.46, .48, .51), .31, .75)
    glass = K.material('bottle_glass', (.67, .83, .84), .17, clear=.69)
    felt = K.material('lining', (.85, .82, .73), .82)
    parts = []
    def box(name, a, b, mat=iron, r=.001):
        return K.box(name, [x*.001 for x in a], [x*.001 for x in b], mat, r, 2)
    base = box('foot', (-42, -83, 0), (156, 83, 9), iron, .003)
    for y in (-69, 69):
        for x in (-4, 91):
            base = K.cut(base, K.extrude('slot', K.rounded_rect((.001*x-.035, .001*y-.005),
                                                              (.001*x+.035, .001*y+.005), .004, 4), -.002, .012, iron))
    parts.extend([base, box('bed', (-41, -54, 9), (155, 54, 22)),
                  box('fixed', (-41, -58, 22), (-17, 58, 57)),
                  box('moving', (17, -58, 22), (40, 58, 57)),
                  box('end', (130, -54, 22), (154, 54, 55), iron, .004)])
    for x in (-17, 14.5):
        parts.append(box(f'liner{x}', (x, -60, 22), (x+2.5, 60, 57), felt, .0005))
    screw = [(0, 40), (9, 40)] + [(10 if i%2 else 8, 43+i*2) for i in range(44)]
    parts.append(K.move(turn('screw', screw+[(8, 155), (6, 156), (6, 202), (0, 202)], steel, 16),
                        (0, 0, .039), (0, 90, 0)))
    parts.append(K.move(turn('lever', [(0, -59), (5, -59), (5, -54), (3, -53),
                                       (3, 53), (5, 54), (5, 59), (0, 59)], steel, 16),
                        (.195, 0, .039), (90, 0, 39)))
    for i in range(4):
        vial = turn(f'vial{i}', [(0, 22), (13, 22), (14.5, 24), (14.5, 59),
                                (11, 64), (11, 68), (13, 69), (13, 74), (12, 75),
                                (9, 75), (8.2, 74), (8.2, 63), (12.6, 58), (12.6, 25), (0, 25)], glass)
        parts.append(K.move(vial, (0, .029*(i-1.5), 0)))
    return parts
