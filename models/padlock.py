"""A 40 mm rekeyable padlock held in a bench fixture. Core axis +y."""
import numpy as np
from models import kit as K
from models.kit import model
from models.breaker_rail import block


def profile(name,delta,y0,y1,m):
    # Round barrel and flat-sided bible, cut in one pass.
    r=5+delta
    b=2.6+delta
    angle=np.arcsin(b/r)
    p=[(r*np.cos(a),r*np.sin(a)) for a in np.linspace(angle,2*np.pi-angle,51)]
    p.extend([(13+delta,-b),(13+delta,b)])
    return K.extrude(name,np.array(p)*.001,y0*.001,y1*.001,m,axes='xzy')


def tail(name,d,y0,y1,m):
    # Rear cruciform driver, with two unequal arms.
    a,b,c=3.7+d,2.6+d,.83+d
    p=[(a,c),(c,c),(c,b),(-c,b),(-c,c),(-a,c),(-a,-c),(-c,-c),(-c,-b),(c,-b),(c,-c),(a,-c)]
    return K.extrude(name,np.array(p)*.001,y0*.001,y1*.001,m,axes='xzy')


@model
def lock_plug():
    nickel=K.material('nickel',(.72,.69,.6),.36,.65)
    brass=K.material('driver',(.72,.51,.23),.4,.6)
    dark=K.material('keyway',(.12,.12,.13))
    core=profile('plug',0,0,26,nickel)
    K.cut(core,block('slot',(-.72,-1,-3.3),(.72,2,3.3),dark))
    return [core,tail('tail',0,26,28.5,brass)]


@model
def padlock():
    green=K.material('anodized',(.06,.42,.18),.35,.53)
    steel=K.material('steel',(.66,.68,.72),.26,.8)
    dark=K.material('inside',(.14,.15,.13),.48)
    brass=K.material('cam',(.77,.51,.22),.4,.67)
    stand=K.material('fixture',(.22,.26,.29))
    body=K.extrude('housing',K.rounded_rect((-.014,-.0095),(.026,.0095),.008),0,.041,green,axes='xzy')
    K.cut(body,profile('bore',.20,-1,26.15,dark))
    K.cut(body,K.extrude('seat',K.circle(.0057,48),.025,.032,dark,axes='xzy'))
    cam=K.extrude('cam',K.circle(.0054,48),.0262,.0318,brass,axes='xzy')
    K.cut(cam,tail('socket',.23,25,29.1,dark))
    arc=[(.006+.012*np.cos(a),.061+.012*np.sin(a),0.) for a in np.linspace(0,np.pi,28)]
    shackle=K.sweep('shackle',[(.018,.041,0),*arc,(-.006,.041,0)],K.circle(.00325,24),steel,(0,0,1))
    return [body,cam,shackle,block('support',(-12,1,-31),(24,40,-9.5),stand)],dict(cam=dict(joint='hinge',axis=[0,1,0],limits=[-1.5,1.5],q0=0.))
