"""Assembly toy mobile crane. Millimetres, pivot bore at the jib origin."""
import numpy as np
from models import kit as K
from models.kit import model
from models.doors import hinged


def box(n,a,b,m,r=0):
    return K.box(n,np.array(a)*.001,np.array(b)*.001,m,r*.001,2)


def roll(n,x,z,r,w,m):
    return K.move(K.revolve(n,np.array([(0,-w),(r,-w),(r,w),(0,w)])*.001,m,36),(x*.001,0,z*.001),(90,0,0))


def colors():
    return [K.material(n,c,.45) for n,c in [('green',(.23,.64,.028)),('grey',(.103,.121,.119)),('ivory',(.87,.86,.76))]]


@model
def crane_jib():
    green,grey,_=colors()
    body=box('arm',(0,-11,-11.5),(75,11,11.5),green,.6)
    K.join(body,roll('boss',0,0,11.5,11,green))
    K.cut(body,roll('eye',0,0,5,18,green))
    p=[body,box('extension',(74,-7,-6),(119,7,6),green,1),
       roll('pulley',119,0,12,10,green),roll('pin',119,0,6,11,grey),roll('bolt',67,0,4.5,12,grey)]
    for y in [-11,11]:
        p.append(box('rib',(14,y-.7,7),(29,y+.7,10),green,.35))
    shape=[(-3,-6.5),(-3,-20),(-9,-26),(-9,-32),(-4,-37),(5,-37),(10,-31),(9,-26),(6,-26),(5,-31),(0,-33),(-4,-30),(-4,-27),(3,-21),(3,-6.5)]
    hook=K.extrude('hook',np.array(shape)*.001,-.003,.003,green,axes='xzy')
    # The round head of the hook sits in a slot behind the cheeks.
    K.cut(p[2],box('slot',(108,-3.5,-16),(131,3.5,-4),green))
    return p+[hook],dict(hook=hinged(hook,(.119,0,0),(-1.45,1.45),0,(0,1,0)))


@model
def mobile_crane():
    green,grey,white=colors()
    tyre=K.material('rubber',(.029,.031,.033))
    p=[box('frame',(-94,-33,17),(82,33,53),grey,3),
       box('body',(-96,-49,51),(83,49,63),green,3),
       box('cab',(-91,-43,61),(-31,43,83),green,3),
       box('window',(-83,-39,82),(-37,39,106),grey,3),
       box('roof',(-88,-43,105),(-31,43,111),grey,2),
       box('deck',(-28,-44,62),(78,44,92),white,3),
       box('rest',(34,-33,91),(68,33,94),white),
       box('swivel base',(-23,-23,90),(23,23,96),white,3)]
    for y in [-43,43]:
        for x in range(-20,67,18):
            p.append(box('stripe',(x,y-1.5,71),(x+12,y+1.5,80),green,.5))
    joints={}
    for i,x in enumerate((-63,50)):
        for j,s in enumerate([-1,1]):
            name=f'wheel{i}{j}'
            wheel=roll(name,0,0,24,10,tyre)
            K.paint(wheel,green,lambda co,n: np.hypot(co.x,co.z)<.016 and abs(n.y)>.9)
            joints[name]=hinged(wheel,(x*.001,s*.044,.024),(-1000,1000),axis=(0,1,0))
            p.append(wheel)
    # Pivot centre at 116. Bottom of arch is 11.5 below the centre.
    yoke=box('yoke',(-19,-19,-19.9),(20,19,-15.5),white)
    K.join(yoke,box('seat',(-14,-13,-16.5),(0,13,-11.5),white))
    K.join(yoke,box('back',(-17,-12,-16),(-12.25,12,1),white))
    for s in [-1,1]:
        y=s*15
        ear=box('cheek',(-13,y-3.4,-17),(13,y+3.4,.5),white)
        K.join(ear,K.move(roll('boss',0,0,13,3.4,white),(0,y*.001,0)))
        K.join(yoke,ear)
    K.cut(yoke,roll('bore',0,0,5,26,white))
    joints['yoke']=hinged(yoke,(0,0,.116),(-1.6,1.6))
    return p+[yoke],joints
