"""Capsule brewer with folding cup shelf. Millimetres."""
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


@model
def tall_mug():
    glaze=K.material('ceramic',(.88,.9,.94),.22)
    stripe=K.material('print',(.2,.52,.54))
    shell=K.revolve('beaker',mm([(0,0),(37,0),(41,22),(41,105),(38,105),(38,6),(0,6)]),glaze,48)
    return [shell,box('handle',(66,-7,24),(78,7,90),glaze,3),
            box('top',(40,-7,84),(73,7,94),glaze,2),
            box('foot',(40,-7,20),(73,7,30),glaze,2),
            K.revolve('print',mm([(41,39),(41.1,39),(41.1,49),(41,49)]),stripe,48)]


@model
def bronze_pod():
    m=K.material('coffee',(.58,.29,.16),.34,.52)
    foil=K.material('foil',(.84,.82,.77),.4,.6)
    return [disk('rim',18.5,0,1.2,foil,k=32),
            K.revolve('cup',mm([(0,1.2),(15,1.2),(13,13),(13,27),(10,29),(0,29)]),m,32)]


@model
def capsule_brewer():
    b=K.material('ebony',(.107,.12,.15),.32)
    m=K.material('metal',(.49,.51,.55),.35,.59)
    wood=K.material('oak',(.63,.45,.32))
    green=K.material('label',(.24,.4,.1))
    ivory=K.material('porcelain',(.9,.91,.9))
    p=[box('counter',(-610,-610,-30),(610,410,0),wood),
       box('wall',(-620,380,0),(620,410,750),ivory),
       box('carton',(-227,76,0),(-91,248,147),ivory,2),
       box('top',(-228,75,147),(-90,249,153),green,1),
       disk('frother',45,0,152,b,198,73),
       disk('ring',46,146,161,m,198,73),
       box('base',(-52,8,0),(52,246,178),b,5),
       box('head',(-50,-42,159),(50,242,181),b,4),
       box('spout',(-14,-60,140),(14,-39,180),m,3),
       box('face',(-49,-40,181),(49,8,222),b,4),
       box('rear',(-49,43,181),(49,238,222),b,4)]
    for s in [-1,1]:
        x=s*31
        p.extend([box('guide',(x-15,8,181),(x+15,38,222),m),
                  box('rail',(x-11,38,181),(x+11,43,222),b),
                  disk('button',7,222,224,ivory,s*18,177)])
    # The opening is wider only at the thin foil flange.
    shelf=K.group('shelf',[box('lip',(-47,-91,-4),(47,0,1),m,1)]
                  +[box('slat',(i-1,-87,1),(i+1,-6,2),m) for i in range(-40,41,8)])
    bail=K.group('lever',[box('bar',(-65,-164,-7),(65,-150,7),b,3),
                         box('shutter',(-44,-87,-6),(44,-18,0),b,1)]
                +[box('arm',(s*60-5,-158,-6),(s*60+5,0,6),b,2) for s in (-1,1)]
                +[box('bridge',(-60,-56,-5),(60,-43,4),b)])
    return p+[shelf,bail]+lamps([(-.29,-.34),(.34,-.2)],1.14),dict(
        shelf=hinged(shelf,(0,0,.039),(0,np.pi/2),axis=(-1,0,0)),
        lever=hinged(bail,(0,.082,.230),(0,np.radians(88)),axis=(-1,0,0)))
