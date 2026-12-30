"""Assembly101 a26. Approximate injection-moulded toys, dimensions in mm."""
from math import cos, sin, pi
from models import kit as K


def mm(v):
    return tuple(x*.001 for x in v)


def box(name, a, b, m, r=0):
    return K.box(name, mm(a), mm(b), m, r*.001, 2)


def ivory():
    return K.material('warm cream', (.94,.87,.68),.28)


def tube(name,x,y,z,h,r,m,bore=0):
    return K.move(K.revolve(name, [mm(p) for p in [(bore,z),(r,z),(r,z+h),(bore,z+h)]],m,32),mm((x,y,0)))


@K.model
def car_chassis():
    m = ivory()
    parts = [box('spine',(-194,-17,0),(-10,17,7),m,1),
             box('step',(-129,-46,0),(-71,46,7),m,1),
             box('tail',(-204,-46,0),(-194,46,14),m,1),
             box('front',(-10,-46,0),(10,46,7),m,1)]
    for side in (-1,1):
        y = 36*side
        parts.append(tube('locating pin',0,y,7,7,3.8,m))
        for x in (-157,-45):
            # Half-round wheel wells either side of the frame, and outboard axles.
            profile = [mm((x+27*cos(i*pi/24),7+27*sin(i*pi/24))) for i in range(25)]
            parts.append(K.extrude('wheel arch',profile,(side*17-2)*.001,(side*17+2)*.001,m,axes='xzy'))
            parts.append(K.move(tube('axle',0,0,0,26,5.6,m,3.3),mm((x,19*side,13)),(-90*side,0,0)))
    for x in (-181,-138,-78,-24):
        parts.append(tube('screw boss',x,0,7,11,6.5,m,4))
    return parts


@K.model
def grille():
    m = ivory()
    bar = box('bumper',(-9,-46,0),(10,46,9),m,2)
    parts = [bar]
    for y in (-36,36):
        K.cut(bar,tube('hole',0,y,-1,11,4.4,m))
        parts.append(K.move(tube('lamp',0,0,-7,16,7,m),mm((0,y,16)),(0,90,0)))
    parts.append(box('radiator',(-10,-14,9),(9,14,30),m,1.6))
    for k in range(6):
        parts.append(box('rib',(9,-12,11+3*k),(10.5,12,12+3*k),m,.4))
    tab = box('tab',(-35,-12,12),(-10,12,17),m,.8)
    K.cut(tab,tube('screw hole',-24,0,10,9,4.9,m))
    return parts+[tab,tube('collar',-24,0,0,12,9,m,7.1)]


@K.model
def car_driver():
    m = K.material('teal',(.05,.28,.26))
    g = K.material('green',(.49,.65,.12))
    return [box('motor',(-47,-22,0),(40,22,38),m,8),
            box('handle',(-46,-80,2),(-17,-22,35),m,5),
            box('button',(-17,-41,10),(-11,-26,27),g,2),
            K.move(tube('chuck',0,0,0,24,14,g),mm((40,0,19)),(0,90,0)),
            K.move(tube('bit',0,0,0,28,5,g),mm((64,0,19)),(0,90,0))]


@K.model
def car_table():
    from models.room import lamps
    return [box('table',(-600,-800,-50),(1300,800,0),K.material('top',(.72,.72,.69)))]+lamps([(-.3,-.25),(.65,.49),(1,-.25)],1.5)
