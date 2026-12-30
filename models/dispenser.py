"""6 mm laser-cut birch. Distances in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(v):
    return np.asarray(v,float)*.001


def wood():
    return K.material('birch',(.89,.76,.58),.59)


def slab(a,b,m=None):
    return K.box('ply',mm(a),mm(b),m or wood())


def disk(x,y,r):
    return K.move(K.extrude('disc',K.circle(.001*r,24),-.002,.009,wood()),mm([x,y,0]))


def edge(o,axis=2):
    o.data.materials.append(K.material('laser',(.19,.105,.071),.65))
    for f in o.data.polygons:
        if abs(f.normal[axis])<.5:
            f.material_index=len(o.data.materials)-1
    return o


@model
def feed_base():
    b=slab((-64,-64,0),(64,64,6))
    for x,y in [(-43,-41),(43,-41),(-43,25),(43,25),(0,-47)]:
        K.cut(b,disk(x,y,6))
    K.cut(b,disk(0,108,62))
    ring=K.revolve('rim',mm([(62,0),(74,0),(74,6),(62,6)]),wood(),40)
    parts=[edge(b),edge(K.move(ring,mm([0,108,0])))]
    for y in range(-40,41,20):
        parts.extend(edge(slab((x,y-5,0),(x+6,y+5,6))) for x in [-70,64])
    return parts


@model
def feed_wall():
    w=slab((-3,-64,0),(3,64,119))
    for y in range(-40,41,20):
        K.cut(w,slab((-5,y-5.15,14.85),(5,y+5.15,21.15)))
    notch=K.move(K.extrude('notch',K.circle(.024,24),-.006,.006,wood()),mm([0,64,66]),(0,90,0))
    K.cut(w,notch)
    return [edge(w,0)]+[edge(slab((-3,y-5,119),(3,y+5,136)),0) for y in range(-50,51,20)]


def deck(upper):
    p=slab((-78,-68,0),(78,68,6))
    for x in [-67,67]:
        for y in range(-50,51,20):
            K.cut(p,slab((x-3.15,y-5.15,-2),(x+3.15,y+5.15,8)))
    K.cut(p,disk(0,-14,29 if upper else 26))
    K.cut(p,slab((-37,23,-2),(37,50,8)))
    for x in [-37,37]:
        K.cut(p,disk(x,36.5,13.5))
    if upper:
        for x in [-49,49]:
            for y in [21,51]:
                K.cut(p,slab((x-3.1,y-4,-2),(x+3.1,y+4,8)))
    return [edge(p)]


@model
def feed_deck():
    return deck(False)


@model
def feed_cover():
    return deck(True)


@model
def feed_table():
    metal=K.material('vise',(.305,.3,.28),.5,.25)
    top=K.material('worktop',(.53,.425,.345),.66)
    p=[slab((-360,-355,-36),(360,329,0),top),
       slab((-56,-59,0),(56,53,15),metal),
       slab((-55,104,0),(55,182,15),metal),
       slab((-1440,-1330,-795),(1440,1330,-740),metal)]
    for x in [-161,161]:
        for y in [-69.03,64.03]:
            p.append(slab((x-9,y,0),(x+9,y+5,12),metal))
        for a,b in [(-14,-3.25),(3.25,14)]:
            p.append(slab((x+a,-45,0),(x+b,48,27),metal))
    return p+lamps([(-.21,-.23),(.23,.17)],1.)
