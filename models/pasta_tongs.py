"""DROID kitchen, millimetres."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(p):
    return np.asarray(p,float)*.001


def box(name,a,b,m,r=0):
    return K.box(name,mm(a),mm(b),m,r*.001)


@model
def spaghetti_tongs():
    steel=K.material('steel',(.71,.72,.70),.28,.75)
    black=K.material('nylon',(.11,.11,.12))
    def arm(s,name):
        parts = [box('steel',(s*5-2.5,5,0),(s*5+2.5,177,16),steel,.7),
                 box('comb',(s*5-3,168,14),(s*5+3,245,19),steel,.85)]
        for y in range(173,244,14):
            parts.append(box('tooth',(s*2.75-2.4,y-3.7,0),(s*2.75+2.4,y+3.7,14.4),steel,.65))
        ob=K.group(name,parts)
        return K.paint(ob,black,lambda p,n: p.y>.168)
    return [K.extrude('pin',K.circle(.007,20),0,.016,steel),arm(-1,'fixed'),arm(1,'right')],dict(
        right=dict(joint='hinge',axis=[0.,0.,-1.],limits=[0.,.319],q0=.319))


def pip(n,mat):
    return K.loft(n, [mm([(5.1*x*w,8.6*y*w,z) for x,y in K.circle(1,12)])
                      for w,z in ((.56,0),(.95,.65),(1,1.5),(.92,2.25),(.5,3))],mat)


@model
def ivory_seed():
    return [pip('seed',K.material('ivory',(.96,.90,.74)))]


@model
def seed_tub():
    plastic=K.material('clear',(.92,.95,.98),.2,clear=.95)
    fill=K.material('fill',(.84,.76,.59))
    parts=[box('floor',(-90,-65,0),(90,65,1.2),plastic),
           box('pile',(-88,-63,1.2),(88,63,23),fill,3)]
    for x in (-90,88.8):
        parts.append(box('side',(x,-65,1.2),(x+1.2,65,57),plastic))
    for y in (-65,63.8):
        parts.append(box('end',(-88.8,y,1.2),(88.8,y+1.2,57),plastic))
    rng=np.random.default_rng(61)
    for x in range(-77,78,22):
        for y in range(-51,52,20):
            parts.append(K.move(pip('seed',fill),mm((x,y,23)),(0,0,rng.uniform(0,180))))
    return parts


@model
def pasta_kitchen():
    dark = K.material('stone',(.24,.23,.19),.33)
    return [box('floor',(-1400,-1400,-970),(1400,1400,-910),dark),
            box('counter',(-640,-427,-38),(640,484,0),dark),
            box('tile',(-1100,484,-200),(1100,540,940),K.material('tile',(.47,.42,.35))),
            *lamps([(-.27,-.52),(.35,.32)],1.2)]
