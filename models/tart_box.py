"""Tart keeper and hinged clips, mm."""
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

from models.doors import hinged


def palette():
    return (K.material('box',(.84,.91,.96),.3,clear=.68),
            K.material('blue',(.23,.39,.68),.38),
            K.material('clip',(.69,.83,.91),.38,clear=.25))


def rim(x,y,z,h,w,m):
    return [box('rail',(-x,v-w/2,z),(x,v+w/2,z+h),m)
            for v in [-y+w/2,y-w/2]]+[
            box('rail',(v-w/2,-y+w,z),(v+w/2,y-w,z+h),m) for v in [-x+w/2,x-w/2]]


@model
def tart_tray():
    clear,blue,grey=palette()
    pastry=K.material('pastry',(.95,.72,.42))
    custard=K.material('curd',(1.,.9,.49))
    red=K.material('berry',(.63,.084,.14))
    p=[box('floor',(-94,-69,0),(94,69,3),clear)]+rim(94,69,3,51,2,clear)+rim(99,74,54,6,7,grey)
    for x in (-45,45):
        for y in (-32,32):
            p.extend([box('puff',(x-39,y-30,3),(x+39,y+30,30),pastry,4),
                      disk('curd',25,30,33,custard,x,y,20)])
            for u,v in [(-8,-6),(8,-7),(0,8)]:
                p.append(disk('raspberry',8,33,46,red,x+u,y+v,12))
    return p


@model
def tart_lid():
    clear,blue,grey=palette()
    p=[box('top',(-102,-77,0),(102,77,3),clear,1)]+rim(101,76,3,2,5,blue)
    # Inner skirt registers against the inside of the container.
    p+=rim(90.8,65.8,-5,5,1.8,grey)
    joints={}
    for name,(x,y),w in [('east',(102,0),27),('west',(-102,0),27),
                         ('near',(0,-77),58),('far',(0,77),58)]:
        a=np.degrees(np.arctan2(y,x))
        parts=[box('tab',(0,-w,-1.25),(24,w,1.25),grey,.5),
               box('return',(14,-w+3,-6.3),(17,w-3,-1),grey,.35)]
        for ob in parts:
            K.move(ob,rot=(0,0,a))
        wing=K.group(name,parts)
        joints[name]=hinged(wing,mm([x,y,1.5]),(0,np.pi/2),axis=(-np.sin(np.radians(a)),np.cos(np.radians(a)),0))
        p.append(wing)
    return p,joints


@model
def tart_counter():
    clear,blue,grey=palette()
    white=K.material('counter',(.86,.84,.77))
    dark=K.material('tin',(.27,.29,.33))
    p=[box('floor',(-1400,-1100,-800),(1400,1400,-734),white),box('table',(-424,-355,-35),(424,550,0),white),
       box('lower',(-96,196,0),(96,334,60),grey,4),
       box('lowerlid',(-102,188,60),(102,342,65),clear,2),
       box('plate',(-319,183,0),(-160,374,59),grey,4),
       box('seal',(-322,180,59),(-157,377,66),blue,2)]
    p += [K.move(o,mm([0,265,0])) for o in rim(101,76,65,3,5,blue)]
    p.append(box('pan',(182,-139,0),(405,113,16),dark,4))
    for x in [221,292,363]:
        for y in [-106,-45,16,77]:
            p.append(disk('well',28,16,17,grey,x,y,20))
    return p+lamps([(-.26,-.26),(.24,.33)],1.02)
