"""Loaded lower dishwasher basket, mm."""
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


@model
def dish_glass_lid():
    glass=K.material('glass',(.66,.78,.82),.16,clear=.72)
    metal=K.material('metal',(.62,.62,.6),.35,.63)
    black=K.material('grip',(.14,.12,.11))
    return [disk('glass',79,-2,2,glass,k=40),
            K.revolve('rim',mm([(78,-4),(86,-4),(86,4),(78,4)]),metal,40),
            disk('washer',22,2,5,metal),disk('post',13,5,15,black,k=24),
            disk('knob',23,15,41,black,k=32)]


@model
def dish_pan():
    black=K.material('dark',(.15,.14,.12),.47)
    base=K.material('base',(.59,.48,.37),.53,.38)
    return [K.revolve('pot',mm([(77,0),(81,0),(74,72),(0,72),(0,69),(70,69)]),black,24),
            disk('bottom',65,72,75,base,k=24)]


@model
def dish_sieve():
    metal=K.material('perforated',(.63,.64,.62),.61,.42)
    return [K.revolve('sieve',mm([(0,0),(34,0),(55,43),(55,47),(52,47),(31,3),(0,3)]),metal,24),
            box('handle',(51,-5,41),(130,5,46),metal)]


@model
def oven_sheet():
    dark=K.material('sheet',(.21,.16,.135),.43,.38)
    return [box('bottom',(-150,-104,0),(150,104,3),dark),
            box('front',(-150,-104,3),(150,-99,28),dark),
            box('back',(-150,99,3),(150,104,28),dark),
            box('side',(-150,-99,3),(-146,99,28),dark),
            box('side',(146,-99,3),(150,99,28),dark)]


@model
def lower_rack():
    metal=K.material('rack',(.57,.59,.62),.45,.54)
    enamel=K.material('enamel',(.89,.9,.88))
    dark=K.material('handle',(.12,.14,.16))
    blue=K.material('glaze',(.12,.31,.44))
    p=[box('floor',(-1440,-1240,-790),(1440,1240,-730),dark),
       box('door',(-286,-336,-42),(286,320,-20),metal,4),
       box('liner',(-242,-236,-19),(242,255,-7),dark),
       box('handle',(-240,-243,-5),(240,-233,57),metal),
       box('rim',(-235,247,0),(235,255,125),metal),
       box('tub',(-279,268,-34),(279,291,372),dark)]
    for x in [-244,238]:
        p.append(box('side',(x,-240,-8),(x+6,254,103),metal))
    for x in range(-221,231,34):
        p.append(box('rail',(x,-235,-7),(x+4,253,0),metal))
    for y in [-193,-129,-54,11,81,178,238]:
        p.append(box('cross',(-241,y,-12),(241,y+4,-7),metal))
    # Top wires under the pan. The two tines beside the plate
    # constrain the rim but pass below the knob.
    for y in [24,131,189]:
        p.append(box('wire',(-236,y,77),(119,y+4,82),metal))
        for x in [-220,-135,-50,35,107]:
            p.append(disk('peg',2,0,78,metal,x,y+2,8))
    for x in [81,109,137,166,196,225]:
        for y in [-174,-77]:
            p.append(disk('tine',2.5,0,79,metal,x,y,10))
    for x in [166,196,226]:
        plate=K.revolve('plate',mm([(0,0),(90,0),(125,17),(125,22),(88,6),(0,6)]),enamel,32)
        band=K.revolve('stripe',mm([(111,15.6),(119,19.2),(119,20.2),(111,16.6)]),blue,32)
        p.extend(K.move(o,mm([x,-88,125]),(0,-90,0)) for o in [plate,band])
    return p+lamps([(-.22,-.4),(.26,.12)],1.15)
