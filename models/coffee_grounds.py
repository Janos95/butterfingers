"""Burr grinder and empty grounds drawer. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model


def m(v):
    return np.array(v)*.001


def box(name,a,b,c,r=0):
    return K.box(name,m(a),m(b),c,.001*r,3)


def disk(name,r,h,c,xyz,rot=(0,0,0)):
    return K.move(K.extrude(name,K.circle(r*.001,40),0,h*.001,c),m(xyz),rot)


def smoked():
    return K.material('smoke',(.092,.074,.085),.22,clear=.37)


@model
def grounds_bin():
    plastic=smoked()
    edge=K.material('edge',(.031,.023,.027),.2)
    cup=box('cup',(-34,-52,0),(34,52,99),plastic,2)
    K.cut(cup,box('inside',(-31.6,-49.6,3),(31.6,49.6,101),plastic,1.1))
    lid=box('lid',(-34,-52,99),(34,52,103),edge,1)
    K.cut(lid,disk('opening',10,7,edge,(0,28,98)))
    return [cup,lid,box('grip',(-32,-55,83),(32,-52,98),edge,1.3)]


@model
def grinder_burr():
    c=K.material('black',(.022,.023,.024),.43)
    trim=K.material('trim',(.41,.42,.44),.3,.7)
    dark=K.material('dial',(.009,.008,.008),.28)
    p=[box('back',(-59,105,0),(59,163,188),c,4),
       box('head',(-59,0,108),(59,106,188),c,1),
       box('hopper',(-57,4,188),(57,159,253),smoked(),5),
       box('cover',(-58,3,253),(58,160,259),dark,3),
       box('switch',(-16,21,259),(16,39,262),trim,1),
       disk('dial',21,14,dark,(0,0,141),(90,0,0)),
       box('index',(-1,-15,151),(1,-14,160),trim),
       box('badge',(-18,-1,171),(18,0,181),trim),
       disk('chute',8,1,dark,(0,80,107))]
    for x in (-1,1):
        p.extend([box('side',(min(34.85*x,59*x),0,0),(max(34.85*x,59*x),105,108),c,.7),
                  box('foot',(min(27*x,35*x),0,0),(max(27*x,35*x),105,3.2),c,.35)])
    return p


@model
def coffee_counter():
    white=K.material('cream',(.71,.68,.6))
    maple=K.material('oak',(.43,.24,.135))
    black=K.material('pot',(.025,.023,.022))
    return [box('worktop',(-800,-585,-35),(780,425,0),maple),
            box('tiles',(-800,370,0),(780,400,900),white),
            box('lamp',(-390,-420,900),(510,200,930),K.material('lit',emit=14)),
            disk('appliance',64,204,black,(-139,158,0)),
            disk('top',61,37,smoked(),(-139,158,204)),
            box('towel',(329,27,0),(489,241,28),white,12)]
