"""Hot rod with exposed screw bore and separate chromed engine."""
from models import kit as K
from models.kit import model


def box(name,a,b,m,r=0):
    return K.box(name,[x*.001 for x in a],[x*.001 for x in b],m,r*.001)


def lathe(name,p,m):
    return K.revolve(name,[(x*.001,z*.001) for x,z in p],m,40)


@model
def hotrod():
    blue=K.material('cobalt',(.05,.31,.61),.28)
    dark=K.material('tire',(.08,.08,.075),.72)
    glass=K.material('tint',(.08,.13,.16),.24,.51)
    silver=K.material('trim',(.86,.86,.8),.29,.68)
    parts=[box('frame',(-36,-161,10),(36,35,38),dark,6),
           box('sill',(-53,-162,41),(53,36,52),blue,5),
           box('glass',(-44,-142,51),(44,-31,85),glass,13),
           box('roof',(-37,-129,80),(37,-53,89),blue,4),
           lathe('socket',[(4,52),(30,52),(30,62),(4,62)],blue)]
    for s in (-1,1):
        for y in (-121,0):
            parts.append(K.move(lathe('wheel',[(0,-9),(21,-9),(21,8),(16,8),(16,6),(0,6)],dark),
                                (.046*s,.001*y,.021),(0,90*s,0)))
            parts.append(K.move(lathe('hub',[(0,6),(14,6),(14,9),(0,9)],silver),
                                (.046*s,.001*y,.021),(0,90*s,0)))
        parts.extend([box('stripe',(s*15-3,-28,60),(s*15+3,27,62),silver),
                      box('side',(s*39-9,-30,52),(s*39+9,30,61),blue,3),
                      box('lamp',(s*36-9,33,43),(s*36+9,37,50),silver,1)])
    return parts


@model
def engine_blower():
    m=K.material('chrome',(.8,.81,.82),.24,.64)
    parts=[lathe('bore',[(4.9,0),(17,0),(17,16),(11,16),(11,19),(4.9,19)],m),
           box('manifold',(-20,9,0),(20,23,18),m,2)]
    for side in (-1,1):
        x=side*18
        parts.append(box('bank',(x-6,-19,0),(x+6,19,24),m,1.5))
        for y in (-13,-5,3,11):
            parts.append(K.move(lathe('rib',[(0,0),(4,0),(4,3),(0,3)],m),(.001*x,.001*y,.024)))
    for x in (-.01,.01):
        parts.append(K.move(lathe('stack',[(0,16),(6,16),(6,29),(7,29),(7,32),(5,32),(5,22),(0,22)],m),(x,.017,0)))
    return parts
