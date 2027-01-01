"""Loose confectionery bins and a hand scoop. Dimensions below in mm."""
from models import kit as K


def mm(p):
    return tuple(x/1000 for x in p)


@K.model
def sweet_bin(pink=False):
    colour = (.82, .39, .32) if pink else (.88, .54, .18)
    plastic = K.material('sherbet', colour, .36)
    loops = [[mm((x, y, z)) for x, y in K.rounded_rect((-a, -a-42), (a, a+42), r, 5)]
             for a, z, r in ((50, 0, 12), (52, 2, 14), (54, 59, 16), (54, 61, 16),
                             (51, 61, 13), (49, 7, 11), (47, 5, 9))]
    return [K.loft('bin', loops, plastic)]


@K.model
def sweet_glass():
    glass = K.material('clear', (.9, .97, 1.), .1, clear=.95)
    profile = [(0, 0), (41, 0), (45, 4), (45, 89), (36, 99), (36, 104),
               (38, 105), (38, 109), (33, 109), (33, 98), (42, 87), (42, 6), (0, 6)]
    return [K.revolve('jar', list(map(mm, profile)), glass, 40)]


@K.model
def sweet_scoop():
    steel = K.material('aluminium', (.61, .66, .72), .27, .77)
    # Open half-round channel narrowing to a flat leading edge.
    section = [(-36, 36), (-36, 21), (-31, 9), (-22, 2), (-13, 0),
               (13, 0), (22, 2), (31, 9), (36, 21), (36, 36)]
    inside = [(x*.93, 2.4+z*.934) for x, z in section]
    loops = [[mm((x, y, min(z, h) if z == 36 else z)) for x, z in section+inside[::-1]]
             for y, h in ((0, 36), (54, 36), (94, 22))]
    parts = [K.loft('blade', loops, steel),
             K.extrude('back', list(map(mm, section)), -.003, 0, steel, axes='xzy')]
    for i in range(10):
        y = -3-8*i
        parts.append(K.box('handle', mm((-9, y-8, 18)), mm((9, y, 35)), steel))
    return parts
