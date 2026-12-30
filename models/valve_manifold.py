"""Three-chamber pump. Millimetres, mating faces at local z=0."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(x):
    return np.asarray(x)*.001


def post(r,a,b,m,p=(0,0),n=10,name='post'):
    return K.move(K.extrude(name,K.circle(.001*r,n),.001*a,.001*b,m),mm([*p,0]))


def ring(r,R,a,b,m):
    return K.revolve('shell',mm([(r,a),(R,a),(R,b),(r,b)]),m,16)


def pos(r):
    return [(0,r),(-.8660254*r,-.5*r),(.8660254*r,-.5*r)]


def white():
    return K.material('ivory',(.94,.87,.7),.39)


@model
def manifold():
    m=white()
    return [post(15,0,6,m,n=20),ring(1.4,2.4,-6,0,m)]+[post(1.86,6,7,m,p,8) for p in pos(10.1)]+[post(1.02,6,10,m,p) for p in pos(-11.85)]


@model
def valve_block():
    m=white()
    b=K.material('rubber',(.084,.073,.074),.66)
    body=post(15,0,9.5,m,n=24)
    for p in pos(-11.85):
        K.cut(body,post(1.28,-1,11,m,p))
    parts=[body]
    for p in pos(6.4):
        parts+=[post(5.55,9.5,9.98,b,p,12),post(1.58,9.98,13,b,p,10)]
    return parts


@model
def pump_star():
    m=white()
    pieces=[post(3.3,3.5,7.5,m),post(.51,7.5,12,K.material('pin',(.61,.62,.61),.3,.6))]
    for p in pos(6.4):
        sleeve=post(3.4,0,7.5,m,p,12)
        K.cut(sleeve,post(1.82,-1,3.95,m,p,10))
        pieces.append(sleeve)
        pieces.append(post(2.2,3.8,7.5,m,np.asarray(p)/2))
    return pieces


@model
def vacuum_motor():
    m=white()
    b=K.material('housing',(.113,.1,.102),.59)
    steel=K.material('can',(.45,.43,.38),.45,.55)
    cam=post(5.1,8.55,14.5,m,n=18,name='eccentric')
    K.cut(cam,post(.70,8,15,m,(-2.45,0)))
    cam.location.x=.00245
    parts=[cam,post(1.1,14.51,16,m,(2.45,0)),ring(13.1,15,.82,16,m),post(15,16,19,m,n=24),
           post(15.7,19,43,b,n=24),post(13.5,43,54,steel,n=24),
           post(5,54,56,steel)]
    for p in pos(-11.85):
        parts+=[post(1.67,0,16,m,p),post(1.02,-3.45,0,m,p)]
    return parts,dict(eccentric=dict(joint='hinge',axis=[0.,0.,1.],limits=[-100.,100.],q0=0.))


@model
def vacuum_jig():
    m=K.material('iron',(.37,.35,.33),.52,.5)
    desk=K.material('worktop',(.46,.36,.29),.61)
    parts=[K.box('bench',mm([-780,-740,-47]),mm([780,740,0]),desk)]
    for x,y,R in [(-104,-55,3.9),(10,32,2.65)]:
        height=50 if x==10 else 10
        seat=ring(R,18,0,height-1,m)
        for u,v in pos(10):
            parts.append(post(1.9,height-1,height,m,(x+u,y+v),8))
        parts.append(K.move(seat,mm([x,y,0])))
    return parts+lamps([(-.17,-.27),(.21,.11)],.78)
