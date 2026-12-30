"""Shift arm. Dimensions in millimetres except at the kit boundary."""


from models import kit as K
from models.kit import model



def m(v):
    return tuple(x/1000 for x in v)


def box(name, lo, hi, mat, r=0):
    return K.box(name, m(lo), m(hi), mat, r/1000, 2)


def turn(name, profile, mat, n=40):
    return K.revolve(name, [m(p) for p in profile], mat, n)


def hexagon(name, flats, bottom, top, mat):
    return K.extrude(name, K.circle(flats/1732.05, 6), bottom/1000, top/1000, mat)


@model
def atv_bench():
    return [box('table', (-800,-305,-32), (800,600,0), K.material('maple', (.61,.45,.29))),
            box('light', (-480,-460,1050), (480,280,1070), K.material('lamp', (1,.98,.95), emit=14.)),
            box('wall', (-900,600,-800), (900,625,1300), K.material('wall', (.75,.74,.71)))]


@model
def atv_shiftbolt():
    from models.metric_thread import metric_stud
    chrome = K.material('chrome',(.68,.65,.62),.29,.79)
    return [*metric_stud(length=.016,sectors=24),hexagon('hex',10,-5,0,chrome)]


@model
def atv_washer():
    return [turn('washer',[(3.25,0),(8,0),(8,1.5),(3.25,1.5)],
                 K.material('steel',(.56,.52,.5),.31,.7),48)]


@model
def atv_linkage():
    alu = K.material('alloy',(.6,.56,.51),.4,.65)
    black = K.material('frame',(.05,.05,.055))
    parts = []
    lever = K.extrude('lever',[m((x,-y)) for x,y in [(-11,-4),(-2,-11),(10,-6),(37,34),
                                            (31,43),(24,43),(-9,8)]],-.008,0,alu)
    K.cut(lever,turn('hole',[(0,-10),(3.4,-10),(3.4,2),(0,2)],alu))
    # +z into engine, -y is up before rotation.
    parts += [lever,turn('hub',[(10,0),(23,0),(23,12),(10,12)],alu),
              box('casting',(-93,-61,12),(25,92,105),alu,8),
              K.sweep('frame',[m(p) for p in [(-16,-114,0),(76,-20,0),(91,14,0),(19,117,0)]],
                      K.circle(.009,16),black,up=(0,0,1)),
              K.sweep('rod',[m(p) for p in [(-92,-98,-9),(31,-39,-9)]],
                      K.circle(.0045,16),alu,up=(0,0,1)),
              K.move(turn('link',[(0,-16),(10,-16),(10,0),(0,0)],black),m((31,-39,0)))]
    for i in range(6):
        parts.append(box(f'fin{i}',(-94,24+i*10,2),(-21,27+i*10,18),alu,1))
    return parts
