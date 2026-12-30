"""Loose hardware from the TacVerse locating pin recording."""
from math import cos, sin, pi
from models import kit as K
from models.kit import model


@model
def cotter_bolt(r, h, bore):
    steel = K.material('nickel', (.56,.55,.51), .32, .63)
    body = K.revolve('bolt', [(0,0),(r+.0028,0),(r+.0028,.003),(r,.003),
                              (r,h-.0005),(r-.0005,h),(0,h)], steel, 36)
    b = bore/cos(pi/28)
    tool = K.revolve('bore', [(0,-.02),(b,-.02),(b,.02),(0,.02)], steel, 28)
    K.cut(body,K.move(tool,(0,0,h-.008),(0,90,0)))
    return [body]


@model
def split_pin(r, length):
    steel = K.material('zinc', (.44,.46,.49), .34, .58)
    # Paired half-round legs of the split pin. The longer one sticks out.
    parts = []
    for side in (1,-1):
        sec = [(r*cos(pi*i/12),side*r*sin(pi*i/12)) for i in range(13)]
        parts.append(K.sweep('long' if side==1 else 'short',
                     [(x,0,0) for x in (0,.004,.008,.012,.016,length-(.003 if side<0 else 0))],
                     sec,steel,up=(0,0,1)))
    eye = [(-3*r+2*r*cos(pi*i/16),2*r*sin(pi*i/16),0) for i in range(4,29)]
    parts.append(K.sweep('eye',[(0,r*.5,0),*eye,(0,-r*.5,0)],
                         [(r*cos(i*pi/6),.5*r*sin(i*pi/6)) for i in range(12)],steel,up=(0,0,1)))
    return parts


@model
def cotter_bench():
    return [K.box('top',(-.15,-.68,-.035),(1.03,.68,0),K.material('white',(.76,.75,.7))),
            K.box('light',(.02,-.58,1.25),(.94,.35,1.28),K.material('panel',(1.,.98,.95),emit=10)),
            K.box('wall',(1.1,-2,-.8),(1.13,2,1.6),K.material('wall',(.61,.63,.61)))]
