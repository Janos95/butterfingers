"""Brew unit, Gaggia Cadorna. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p, float)*.001


def box(n, a, b, m, r=0):
    return K.box(n, mm(a), mm(b), m, r*.001)


def pin(n,x,z,lo,hi,r,m):
    return K.move(K.extrude(n,K.circle(.001*r,32),lo*.001,hi*.001,m),mm((x,0,z)),(-90,0,0))


def colours():
    return (K.material('ABS',(.145,.14,.15),.41),
            K.material('charcoal',(.21,.21,.23),.45),
            K.material('yellow',(.97,.78,.08),.44),
            K.material('metal',(.72,.71,.72),.33,.43))


@model
def coffee_brewer():
    black,grey,yellow,steel = colours()
    parts = [box('desk',(-750,-600,-35),(750,485,0),K.material('desk',(.73,.71,.69))),
             box('wall',(-1100,490,0),(1100,520,1100),K.material('wall',(.83,.8,.76))),
             box('base',(-250,-12,0),(115,248,65),black,6),
             box('tray',(-325,-10,14),(-250,245,35),steel,4),
             box('pump',(-230,96,65),(115,248,347),black,4),
             box('fascia',(-230,0,65),(-105,96,340),steel,5),
             box('lip',(-106,0,182),(-83,96,334),grey,2),
             box('right',(93,0,65),(115,96,347),black),
             box('hood',(-230,0,309),(115,96,347),grey,4),
             box('hopper',(-156,17,347),(98,238,380),black,8),
             box('basin',(-101,0,65),(-73,80,108),grey,2),
             box('sill',(-106,0,65),(93,96,79),grey),
             box('hinge',(101,-18,74),(114,0,339),black),
             box('door',(113,-18,74),(327,-7,339),black,3)]
    for x in range(147,306,17):
        parts.append(box('rib',(x,-22,235),(x+4,-18,316),grey))
    # Channels, 7 mm clear on 5 mm runners. 1 mm each end to side wall.
    for a,b,c,d in ((-81,-60,-81,-72),(60,81,72,81)):
        parts += [box('runner',(a,0,117),(b,96,132),grey),
                  box('runner',(a,0,139),(b,96,148),grey),
                  box('web',(c,0,132),(d,96,139),grey)]
    parts += [box('key',(-6,82,150),(6,96,161),steel,.65),
              box('ledge',(44,66,237),(82,75,248),grey),
              box('anchor',(75,66,237),(93,96,248),black)]
    return parts+lamps([(-.32,-.54),(.4,-.36)],1.15)


@model
def brew_group():
    black,grey,yellow,steel = colours()
    face = [(-56,0),(56,0),(56,112),(27,112),(27,135),(-14,135),(-42,173),(-80,147),(-56,90)]
    cover = K.extrude('front',mm(face),0,.005,black,.0008,axes='xzy')
    rear = K.extrude('rear',mm(face),.089,.095,black,.0008,axes='xzy')
    K.cut(rear,box('tab clearance',(44,86,96),(60,99,124),black))
    body = box('drive',(-44,4,0),(44,90,71),black,3)
    for ob in (rear,body):
        K.cut(ob,box('socket',(-8,75,36.5),(8,99,51.5),grey))
    parts = [cover,rear,body,pin('hub',0,44,-3,0,11,yellow),
             box('bottom',(-56,4,0),(56,89,9),grey,1),
             box('carrier',(-56,4,11),(56,89,35),black),
             box('seat',(-31,5,70),(39,89,116),grey,2),
             box('feed',(-63,5,120),(-17,89,146),black,4),
             pin('pipe',-47,145,0,95,9,grey),
             box('bar',(0,-34,79),(37,-6,121),grey,2),
             box('root',(0,-7,77),(37,0,122),black,1),
             box('rail',(-71,1,21),( -55,94,26),grey,.5),
             box('rail',(55,1,21),(71,94,26),grey,.5),
             box('track',(31,67,70),(44,88,118),black)]
    nose = K.extrude('hook',mm([(0,-19),(12,-19),(12,0),(16,0),(16,9),(6,19),(0,19)]),.045,.055,yellow,axes='yzx')
    hook = K.group('catch',[nose])
    hook.location=mm((0,76,110))
    return parts+[hook], dict(catch=dict(joint='slide',axis=[0.,0.,-1.],limits=[0.,.007],q0=0.))
