"""Mascara case, dimensions in mm except for helical ridges."""
from math import radians

from models import kit as K
from models.threads import ridge


def _cyl(name, r, a, b, mat):
    return K.revolve(name, K.mm([(0, a), (r, a), (r, (a+b)/2), (r, b), (0, b)]), mat, 48)


@K.model
def mascara_tube():
    black, grey = K.material('ink', (.024, .021, .027), .39), K.material('pearl', (.48, .43, .42), .33, .32)
    prof = [(0, 0), (8, 0), (9, 1), (9, 65.5), (5.6, 65.5), (5.6, 73), (3.5, 73), (3.5, 64), (6, 64), (6, 5), (0, 5)]
    return [K.revolve('tube', K.mm(prof), black, 48),
            K.tube('sleeve', .0088, .0091, .001, .063, grey, 48),
            ridge('thread', .0056, .0008, .00136, .003, .70, 0, .0682, black, foot=.00025)]


@K.model
def mascara_wand():
    rose, edge = K.material('rose', (.77, .49, .48), .41), K.material('ruby', (.68, .065, .113), .32, .28)
    black = K.material('ink', (.024, .021, .027), .5)
    cap = [(6.75, -7.5), (9, -7.5), (9, 32), (8, 33), (0, 33), (0, 0), (6.75, 0)]
    brush = [(0, -63), (2.6, -63), (3.15, -62), (3.15, -44), (2.6, -43), (0, -43)]
    return [K.revolve('cap', K.mm(cap), rose, 48),
            _cyl('button', 8, 33, 34, edge),
            K.tube('rim', .0089, .00915, -.0075, -.0058, edge, 48),
            ridge('thread', .00675, -.0008, .00136, .003, .68, radians(168), -.00555, black, foot=.00025),
            _cyl('stem', 1.8, -43, 0, black),
            K.revolve('brush', K.mm(brush), black, 48)]
