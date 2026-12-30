"""Printed flange pair from GIM Industrial Assembly, dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p,float)*.001


def box(n,p,q,m,r=0):
    return K.box(n,mm(p),mm(q),m,r*.001,2)


def disk(n,r,z,Z,m,x=0,y=0,k=48):
    return K.move(K.extrude(n,K.circle(r*.001,k),z*.001,Z*.001,m),mm([x,y,0]))


def plate(m,dark):
    p=disk('rim',45,-9 if dark else 0,0 if dark else 8,m,k=96)
    if dark:
        K.cut(p,disk('bore',22,-16,16,m,k=80))
    bolts=[]
    for j in range(6):
        a=np.pi*j/3
        x,y=34*np.cos(a),34*np.sin(a)
        if dark or j%2==0:
            K.cut(p,disk('bore',5.8,-20,20,m,x,y,40))
        else:
            bolts.extend([disk('bolt',5,-15,.2,m,x,y,40),disk('head',8.7,8,17,m,x,y,6)])
    return [p]+bolts


@model
def flange_cap():
    white=K.material('pla',(.94,.935,.91),.57)
    prof=[(0,-10),(21,-10),(21,8),(24,8),(24,29)]
    prof.extend([(24*np.cos(t),29+17*np.sin(t)) for t in np.linspace(0,np.pi/2,13)[1:]])
    return plate(white,False)+[K.revolve('boss',mm(prof),white,72)]


@model
def flange_receiver():
    dark=K.material('black filament',(.11,.098,.091),.55)
    white=K.material('mount',(.85,.84,.80))
    return plate(dark,True)+[K.revolve('pipe',mm([(22,-78),(26,-78),(26,-9),(22,-9)]),white)]


@model
def flange_table():
    white=K.material('wall',(.84,.84,.82))
    alu=K.material('extrusion',(.61,.63,.63),.42,.45)
    green=K.material('block',(.08,.55,.34))
    parts=[box('table',(-650,-550,-30),(670,430,0),white),box('wall',(-650,430,0),(690,450,900),white),
           box('panel',(340,-420,0),(360,430,780),white),
           box('rail',(-210,162,0),(340,192,30),alu),box('channel',(-210,173,30),(340,181,30.4),white),
           box('cross',(-210,192,0),(-180,430,30),alu),
           box('plate',(-140,145,31),(-78,207,42),green,2),
           box('stand',(60,142,31),(130,213,46),white,1),
           box('block',(72,157,46),(118,196,80),white)]
    for x in [-131,-87]:
        for y in [154,198]:
            parts.append(disk('screw',5,42,43,alu,x,y,16))
    return parts+lamps([(-.35,-.23),(.24,-.39)],1.06)
