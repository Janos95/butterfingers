"""AgileX ice transfer, dimensions in mm."""
from models import kit as K



@K.model
def ice_stem():
    glass = K.material('roadster_crystal', (.88,.95,.98), .09, clear=.985)
    profile = [(0,0),(35,0),(35,2),(9,5),(4,9),(3,15),(3,76),(5,85),(12,91),
               (23,98),(31,109),(36,121),(39,135),(40,150),(39,169),(36,190),(33,205),
               (31.5,205),(34.5,190),(37.5,169),(38.5,150),(37.5,135),(34.5,121),
               (29.5,110),(21,100),(10,95),(0,94)]
    return [K.revolve('glass', list(map(K.mm,profile)), glass, 48)]


@K.model
def tub():
    tub = K.material('roadster_tub_wall', (.86,.92,.97), .26, clear=.82)
    bed = K.material('roadster_packed', (.76,.88,.93), .42, clear=.48)
    profile = [(0,0),(74,0),(76,3),(77,78),(80,78),(80,81),(75,81),(74,4),(0,4)]
    return [K.revolve('tub', list(map(K.mm,profile)), tub, 48),
            K.revolve('packed',list(map(K.mm,[(0,4),(74,4),(74,70),(0,70)])), bed, 48)]


@K.model
def ice_scoop():
    plastic = K.material('roadster_frost', (.80,.9,.96), .35, clear=.63)
    parts = [K.box('floor', K.mm((-41,-26,0)), K.mm((41,26,2)), plastic),
             K.box('heel', K.mm((39,-26,2)), K.mm((41,26,32)), plastic)]
    for y in (-26,24):
        parts.append(K.extrude('edge', list(map(K.mm,[(-41,2),(39,2),(39,32),(2,32),(-41,18)])),
                               y/1000,(y+2)/1000,plastic,axes='xzy'))
    for i in range(14):
        x = 41+7*i
        parts.append(K.box('grip', K.mm((x,-9,24)), K.mm((x+7,9,31)), plastic))
    return parts


@K.model
def ice_chip():
    ice = K.material('roadster_ice', (.69,.86,.97), .21, clear=.68)
    return [K.box('piece', K.mm((-9,-9,0)), K.mm((9,9,18)), ice, .003, 1)]
