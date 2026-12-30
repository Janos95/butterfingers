"""Ten-way insert and task board, mm."""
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


pins=[(x,y) for x in (-4.5,4.5) for y in (-14,-7,0,7,14)]
guides=[(-5,21),(3,-21)]


def materials():
    return (K.material('nylon',(.655,.68,.68),.53),
            K.material('steel',(.64,.67,.7),.29,.65),
            K.material('ink',(.31,.21,.51)))


@model
def connector_insert():
    grey,metal,ink=materials()
    core=box('insert',(-13.5,-23,0),(13.5,23,25),grey,.45)
    pieces=[core]
    for x,y in pins:
        K.cut(core,disk('entry',2.85,16,28,metal,x,y,16))
        pieces += [disk('termination',2.72,16,16.5,metal,x,y,16),
                   K.move(K.revolve('pin',mm([(0,-7),(.94,-7),(1.25,-6.35),(1.25,0),(0,0)]),metal,16),mm([x,y,0]))]
    for x,y in guides:
        pieces.append(disk('guide',1.65,-9,0,metal,x,y,16))
    for s in (-1,1):
        y=s*28.5
        tab=box('ear',(-17,y-3.5,4),(17,y+3.5,7),metal,.5)
        for x in (-13.5,13.5):
            K.cut(tab,disk('lug',1.8,2,9,metal,x,y,16))
        pieces.extend([tab,box('end',(-8,y-3.5,7),(8,y+3.5,20),grey,.6),
                       disk('screw',3.65,20,23,metal,0,y,24),
                       box('slot',(-2,y-.4,23),(2,y+.4,23.2),grey)])
    return pieces+[box('dot',(8,-2,25),(12,2,25.1),ink),
                   box('stripe',(-.6,-9,25),(.6,8,25.1),ink)]


@model
def connector_socket():
    grey,metal,ink=materials()
    face=box('housing',(-13.5,-24,-14),(13.5,24,0),grey)
    for x,y in pins:
        K.cut(face,disk('mouth',1.5,-2,1,grey,x,y,16))
        K.cut(face,disk('contact well',2.76,-11,-1,grey,x,y,16))
    for x,y in guides:
        K.cut(face,disk('key',1.9,-11,1,grey,x,y,16))
    parts=[face,box('base',(-17,-32,-27),(17,32,-14),grey,.65),
           box('mark',(13.5,-2,-10),(13.6,2,-5),ink)]
    for y in (-28.5,28.5):
        for x in (-13.5,13.5):
            parts.append(disk('fastener',2.8,-14,-10,metal,x,y,16))
    return parts


@model
def connector_board():
    grey,metal,ink=materials()
    white=K.material('panel',(.94,.935,.89))
    black=K.material('rubber',(.1,.095,.095))
    parts=[box('table',(-575,-400,-30),(650,720,0),grey),
           box('plate',(-226,146,0),(234,562,14),white,1),
           box('park',(-23,-36,0),(23,36,5),white,1),
           box('rack',(-74,175,14),(62,225,20),metal),
           box('block',(-113,335,14),(-83,374,116),black,3)]
    for y in [-29,24]:
        parts.append(box('ledge',(-19,y,5),(19,y+5,21),white))
    for x in (-48,-5,38):
        parts.extend([disk('boss',10,20,26,metal,x,200),disk('post',6,26,49,metal,x,200)])
    for x,y,r,h,m in [(-50,431,10,42,metal),(161,402,12,105,black),
                       (-140,502,8,65,metal),(83,502,7,49,metal),
                       (-93,-28,31,19,white),(34,-114,20,13,metal)]:
        parts.append(disk('neighbour',r,14 if y>0 else 0,h,m,x,y))
    return parts+lamps([(-.32,-.19),(.28,.35)],1.06)
