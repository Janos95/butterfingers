"""Multifix holder, measured against the post in the workshop film, millimetres."""
import numpy as np
from models import kit as K
from models.kit import model


def slab(name, points, z, top, mat):
    return K.extrude(name, np.array(points)*.001,z*.001,top*.001,mat)


def box(name,lo,hi,mat,r=0):
    return K.box(name,np.array(lo)*.001,np.array(hi)*.001,mat,r*.001,2)


def roundpart(name,x,y,r,z,top,mat,n=36):
    return K.move(K.revolve(name,np.array([(0,z),(r,z),(r,top),(0,top)])*.001,mat,n),(x*.001,y*.001,0))


def teeth(first,last,clearance):
    a=np.radians(np.arange(first,last+1)*4.5)
    r=np.where(np.arange(first,last+1)%2,29.,30.3)+clearance
    return np.column_stack((r*np.cos(a),r*np.sin(a))).tolist()


def steel():
    return K.material('tool steel',(.19,.205,.216),.34,.74)


@model
def tool_holder_turret():
    grey=steel()
    bed=K.material('cast iron',(.085,.097,.103),.55,.49)
    silver=K.material('bright',(.64,.66,.65),.29,.84)
    p=[box('slide',(-210,-80,0),(200,80,23),bed,2),
       box('compound',(-91,-55,23),(167,55,47),grey,1),
       box('shoulder',(-77,-46,47),(78,46,56),silver,.8),
       slab('forty teeth',teeth(0,79,0),56,102,grey),
       roundpart('cap',0,0,27,102,105,silver),
       roundpart('stud',0,0,12,105,117,grey),
       roundpart('nut',0,0,15,106,113,silver,6),
       roundpart('socket',0,0,6,117,117.2,bed,6)]
    for y in [-32,32]:
        p.append(box('way',(81,y-6,47),(160,y+6,47.4),bed,.2))
    return p


@model
def clamp_ring():
    grey=steel()
    a=np.linspace(-np.radians(133.5),np.radians(133.5),85)
    xy=np.column_stack((np.cos(a),np.sin(a)))
    p=[slab('slack collar',np.vstack((34.3*xy,30.75*xy[::-1])),0,44,grey)]
    for s in [1,-1]:
        clip=[(-29,21.55),(-21.95,21.55),(-20.5,23.3),(-22.8,25.5),(-25.4,25.5),(-25.4,29),(-29,29)]
        p.append(slab('hook',[(x,y*s) for x,y in clip[::s]],0,44,grey))
    p.extend([box('ear',(32,-6,0),(44,6,44),grey,1),
              roundpart('pin',39,0,5,44,53,K.material('brass',(.65,.47,.21),.29,.65))])
    return p


@model
def lathe_holder():
    grey=steel()
    bright=K.material('polished',(.53,.55,.56),.28,.8)
    side=[(-65,-36),(-23.8,-36),(-23.8,-26.1),(-24.85,-26.1),(-24.85,-29.55),
          (-29.55,-29.55),(-29.55,-21),(-22.13,-21)]
    profile=side+teeth(31,49,.14)[::-1]
    profile+=[(x,-y) for x,y in side[::-1]]
    body=slab('holder',profile,0,46,grey)
    K.cut(body,box('tool slot',(-72,-39,10),(-45,39,32),grey))
    K.cut(body,roundpart('bore',-58,-25,3.7,31,49,grey))
    p=[body]
    for y in (-4,21):
        p.extend([roundpart('set screw',-56,y,3.8,23,48,bright),
                  roundpart('square',-56,y,6.4,48,55,bright,4)])
    p.extend([roundpart('adjuster',-36,0,7,46,53,bright,6),
              roundpart('stop',-36,0,3.5,53,66,grey)])
    return p
