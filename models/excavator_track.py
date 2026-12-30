"""Assembly101 yellow toy excavator. Millimetres."""
from math import sin, cos, pi
from models import kit as K
from models.kit import model
from models.microscope_stage import box, disc


def paint():
    return (K.material('tread',(.047,.046,.051),.63), K.material('yellow',(.96,.51,.015),.39),
            K.material('frame',(.105,.101,.102),.5), K.material('red',(.71,.029,.025),.42))


def crawler():
    black, yellow, grey, red = paint()
    arc = [(23*cos(i*pi/24),32+23*sin(i*pi/24)) for i in range(25)]
    belt = K.extrude('belt',[(x*.001,y*.001) for x,y in arc+[(-x,-y) for x,y in arc]],.004,.022,black)
    rings = []
    for y in (-32,32):
        K.cut(belt,disc('bore',0,y,5.5,3,23,black))
        K.cut(belt,disc('seat',0,y,7.55,3,6,black))
        rings.append(K.move(K.revolve('wheel',[(.00755,0),(.021,0),(.021,.004),(.00755,.004)],yellow,48),(0,y*.001,0)))
        rings.append(K.move(K.revolve('rim',[(.009,.022),(.017,.022),(.017,.023),(.009,.023)],grey,48),(0,y*.001,0)))
    K.cut(belt,disc('centre',0,0,4,3,23,black))
    for x in (-24,23):
        for y in range(-30,31,6):
            rings.append(box('rib',(x,y-1.5,5),(x+1,y+1.5,21),grey))
    return [belt,*rings]


@model
def excavator_track():
    return crawler()


@model
def excavator():
    black,yellow,grey,red = paint()
    parts = [K.move(ob,(0,0,.023),(180,0,0)) for ob in crawler()]
    parts.extend([box('axles',(-21,-54,23),(25,54,87),grey),
                  box('motor',(25,-63,15),(45,67,95),yellow),
                  box('counterweight',(45,-62,17),(78,1,93),yellow),
                  box('grille',(53,-64,26),(72,-62,84),black),
                  box('cab',(45,2,20),(90,47,90),yellow),
                  box('glass',(54,5,18),(87,45,92),black),
                  box('roof',(90,0,18),(95,49,92),yellow),
                  box('boom',(32,64,43),(53,141,67),grey),
                  box('stick',(-29,120,44),(32,140,66),black),
                  box('bucket',(-55,95,25),(-29,142,85),grey),
                  disc('pin',42,130,7,67,71,red)])
    for y in (-32,32):
        parts.append(K.move(K.revolve('boss',[(.0047,.087),(.007,.087),(.007,.092),(.0047,.092)],red,40),(0,y*.001,0)))
    return parts


@model
def spare_track_bolt():
    red=paint()[-1]
    return [K.move(K.revolve('bolt',[(0,-.019),(.0045,-.019),(.0045,.012),(.008,.012),(.008,.019),(0,.019)],red,24),rot=(90,0,0))]
