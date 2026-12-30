"""Toy tool bench, millimetres. Z is up the double-ended driver."""
from math import cos, sin, pi
from models import kit as K
from models.kit import model
from models.microscope_stage import box, disc, rail


def cross(a,b,h,z,mat):
    points=[(-a,-b),(-b,-b),(-b,-a),(b,-a),(b,-b),(a,-b),
            (a,b),(b,b),(b,a),(-b,a),(-b,b),(-a,b)]
    return K.extrude('cross',[(x*.001,y*.001) for x,y in points],h*.001,z*.001,mat)


@model
def trestle_screwdriver():
    grey=K.material('slate',(.28,.29,.34),.42)
    end=K.material('bit',(.16,.17,.21),.42)
    socket=K.revolve('socket',[(0,0),(.012,0),(.012,.017),(.009,.017),(.009,.007),(0,.007)],grey,24)
    return [cross(6,1.7,0,10,end),disc('shoulder',0,0,6.8,10,16,end),
            disc('shaft',0,0,5,16,80,grey),
            rail('flat',[(-5,80),(5,80),(6.8,95),(-6.8,95)],-1.5,1.5,grey),
            box('arm',(-6,0,42),(6,55,54),grey),
            K.move(socket,(0,.055,.048),(-90,0,0))]


@model
def trestle():
    red=K.material('red',(.64,.063,.051),.58)
    dark=K.material('black',(.039,.04,.048),.45)
    top=box('top',(-69,-28,75),(69,28,82),red)
    K.cut(top,disc('hole',-32,0,6.5,74,83,red))
    parts=[top]
    for x in (-65,59):
        for s in [-1,1]:
            parts.append(K.extrude('leg',[(s*y*.001,z*.001) for y,z in [(15,75),(22,75),(42,0),(35,0)]],x*.001,(x+6)*.001,red,axes='yzx'))
        parts.append(box('brace',(x,-32,23),(x+6,32,30),red))
    for x,a in [(0,0),(32,.23)]:
        loop=[(.011*cos(a+i*pi/3),.011*sin(a+i*pi/3)) for i in range(6)]
        head=K.extrude('screw',loop,.082,.094,dark)
        K.cut(head,cross(6.45,2.1,85.5,95,dark))
        parts.append(K.move(head,(x*.001,0,0)))
    return parts
