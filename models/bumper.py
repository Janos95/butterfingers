"""Mercator bumper section and plug-in proximity sensor. Dimensions estimated from the assembly video."""
from models import kit as K


def cylinder(name, x, y, radius, bottom, top, mat, sides=16):
    return K.move(K.revolve(name, [(0, bottom), (radius, bottom), (radius, top), (0, top)], mat, sides), (x, y, 0))


@K.model
def proximity_module():
    black = K.material('nylon', (.075, .078, .097), .38)
    pcb = K.material('board', (.132, .135, .145))
    gold = K.material('pads', (.86, .68, .30), .28, .65)
    steel = K.material('socket', (.45, .48, .51), .3, .66)
    shell = K.extrude('case', K.rounded_rect((-.008, -.016), (.008, .016), .005, 4), .004, .012, black, .00035, 1)
    parts = [shell, cylinder('optics', 0, 0, .0044, .001, .004, black)]
    for i, y in enumerate((-.0105, .0105)):
        K.cut(shell, cylinder('bore', 0, y, .00145, .003, .013, black))
        tube = K.revolve(f'tube{i}', [(.00145, 0), (.00195, 0), (.00245, .00065), (.00245, .004), (.00145, .004)], black, 16)
        parts.append(K.move(tube, (0, y, 0)))
        parts.append(K.move(K.revolve(f'contact{i}', [(.00145, .012), (.002, .012), (.002, .01215), (.00145, .01215)], gold, 16), (0, y, 0)))
    parts.append(K.box('board', (-.0077, -.0065, .012), (.0077, .0065, .0126), pcb))
    for i, x in enumerate((-.003, .003)):
        parts.append(K.box(f'connector{i}', (x-.002, -.0058, .0126), (x+.002, .0058, .0143), black, .00025, 1))
        parts.append(K.box(f'contacts{i}', (x-.00085, -.005, .0143), (x+.00085, .005, .0146), steel))
    return parts


@K.model
def sensor_bumper():
    white = K.material('printed', (.94, .935, .91), .58)
    grey = K.material('hinge', (.63, .66, .73))
    steel = K.material('bolt', (.69, .69, .66), .3, .68)
    parts = []
    for i, (a, b, holes) in enumerate([(-.397, -.281, [-.345]), (-.259, -.121, [-.195]),
                                       (-.099, .099, [-.047, -.024, .024, .047]),
                                       (.121, .259, [.195]), (.281, .397, [.345])]):
        plate = K.box(f'panel{i}', (a, -.036, 0), (b, .019, .006), white, .00065, 1)
        for x in holes:
            K.cut(plate, cylinder('window', x, 0, .0061, -.001, .008, white, 24))
            for y in (-.0105, .0105):
                cutter = K.revolve('socket', [(0, -.001), (.0037, -.001), (.0037, .0052), (.0045, .006), (.0045, .007), (0, .007)], white, 16)
                K.cut(plate, K.move(cutter, (x, y, 0)))
        parts += [plate, K.box(f'rim{i}', (a, -.036, .006), (b, -.032, .017), white, .0005, 1)]
        for j, (left, right) in enumerate(zip([a]+[x+.015 for x in holes], [x-.015 for x in holes]+[b])):
            if right-left > .01:
                parts.append(K.box(f'rib{i}_{j}', (left, -.009, .006), (right, .009, .009), white, .0005, 1))
        for j, x in enumerate((a+.009, b-.009)):
            parts.append(cylinder(f'bolt{i}_{j}', x, -.025, .0028, .006, .0074, steel))
        if i:
            parts.append(K.box(f'joint{i}', (a-.022, -.034, 0), (a, .017, .002), grey))
    return parts


@K.model
def blue_cutting_mat():
    return [K.box('mat', (-.42, -.15, -.003), (.42, .23, 0), K.material('blue_vinyl', (.26, .38, .64), .73), .001)]
