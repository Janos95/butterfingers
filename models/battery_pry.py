"""Printed puck with a recessed AAA slot. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p,float)*.001


def box(n,p,q,m,r=0):
    return K.box(n,mm(p),mm(q),m,r*.001)


@model
def spudger():
    orange=K.material('nylon',(.97,.43,.096),.45)
    return [K.extrude('blade',mm([(-.25,0),(.25,0),(1.8,12),(3,23),(3,103),(-3,103),(-3,23),(-1.8,12)]),
                      -.0045,.0045,orange,axes='xzy')]


@model
def battery_cell():
    tin=K.material('terminals',(.68,.66,.64),.32,.7)
    black=K.material('band',(.125,.13,.15),.41,.35)
    wrap=K.material('alkaline',(.93,.53,.13),.45,.4)
    a=K.revolve('cell',mm([(0,0),(1.55,0),(1.8,.22),(1.8,1.38),(4.65,1.38),(5.24,1.82),
                           (5.24,7.7),(5.24,43.78),(4.8,44.5),(0,44.5)]),tin,40)
    a.data.materials.append(black)
    a.data.materials.append(wrap)
    for f in a.data.polygons:
        z=f.center.z*1000
        f.material_index=1 if 1.82<z<7.7 else 2 if 7.7<z<43.78 else 0
    return [K.move(a,rot=(0,90,0))]


@model
def battery_puck():
    pale=K.material('printed',(.75,.74,.79),.63)
    black=K.material('slot',(.13,.12,.15),.5)
    tin=K.material('contacts',(.67,.65,.63),.31,.7)
    disk=K.move(K.extrude('puck',K.circle(.045,72),-.024,.00565,pale,.00045,2),(.026,0,0))
    K.cut(disk,box('cut',(-1,-6.65,-6),(53.4,6.65,7),black))
    parts=[disk,box('bottom',(-.98,-6.63,-5.99),(53.38,6.63,-5.25),black),
           box('plate',(-.99,-5.4,-5.2),(0,5.4,1.98),tin,.09),
           box('heel',(52.91,-5.4,-5.2),(53.39,5.4,5.2),tin)]
    for s in [-1,1]:
        parts.append(box('side',(-.99,s*6.28-.35,-5.25),(53.39,s*6.28+.35,5.64),black))
        parts.append(box('clamp',(-3,s*48-3,-23),(55,s*48+3,2),black,.4))
    for i in range(3):
        a=K.revolve('seat',mm([(4.1-i*.35,0),(4.83-i*.35,0),(4.83-i*.35,.7),(4.1-i*.35,.7)]),tin,28)
        parts.append(K.move(a,mm((52.14-i*1.1,0,0)),(0,90,0)))
    return parts


@model
def battery_mat():
    return [box('desk',(-620,-550,-30),(610,550,0),K.material('green',(.29,.52,.43))),
            box('wall',(-900,550,0),(940,580,1100),K.material('wall',(.75,.74,.73)))]+lamps([(-.35,-.42),(.34,-.36)],1.05)
