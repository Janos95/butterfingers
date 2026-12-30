"""Assembled lower body, four free wheels and a removable shell. mm."""
import numpy as np
from models import kit as K
from models.kit import model


def mm(a):
    return np.array(a)*.001


def box(n,a,b,m,r=0.):
    return K.box(n,mm(a),mm(b),m,r*.001)


def hole(body,x,mat):
    K.cut(body,K.move(K.extrude('fixing',K.circle(.0045,24),.030,.060,mat),(x*.001,0,0)))


@model
def roadster():
    cocoa=K.material('roadster_brown',(.185,.058,.026),.31)
    black=K.material('roadster_rubber',(.024,.024,.026),.64)
    red=K.material('roadster_hub',(.69,.017,.022),.32)
    grey=K.material('roadster_rim',(.6,.62,.63),.28,.56)
    yellow=K.material('roadster_sill',(.98,.54,.022),.29)
    motor=box('motor',(23,-27,14),(75,27,46),cocoa,1.8)
    hole(motor,33,cocoa)
    parts=[box('chassis',(-79,-29,7),(79,29,17),black,3),motor,
           box('seat',(-49,-28,15),(15,28,28),cocoa,3),
           box('dash',(-44,-26,27),(-37,26,42),cocoa,2),
           box('back',(-6,-26,26),(12,26,38),cocoa,2)]
    joints={}
    for s in [-1,1]:
        sign=lambda y: y if s>0 else -y
        parts.append(box('step',(-34,min(sign(27),sign(44)),6),(34,max(sign(27),sign(44)),19),yellow,2))
        for x in (-54,54):
            def disc(n,r,h,m):
                return K.move(K.extrude(n,K.circle(.001*r,48),-.001*h,.001*h,m),rot=(90,0,0))
            n='wheel'+str(len(joints))
            w=K.group(n,[disc('tire',18,7,black),disc('rim',11,7.2,grey),disc('cap',7,7.7,red)])
            w.location=(x*.001,.038*s,.018)
            parts.append(w)
            joints[n]=dict(joint='hinge',axis=[0.,1.,0.],limits=[-100.,100.],q0=0.)
    return parts,joints


@model
def sky_shell():
    blue=K.material('roadster_turquoise',(.025,.44,.72),.23)
    red=K.material('roadster_lamps',(.7,.022,.014),.23)
    deck=box('deck',(19,-39,46),(84,39,55),blue,1.6)
    hole(deck,33,blue)
    parts=[deck,box('tail',(76,-34,21),(84,34,48),blue,1.8),
           box('front',(19,-27,38),(22,27,48),blue,.4),
           box('window',(-10,-36,57),(-5,36,63),blue,1.6)]
    for s in [-1,1]:
        def panel(n,p,y,w):
            return K.extrude(n,mm(p),.001*(s*y-w/2),.001*(s*y+w/2),blue,axes='xzy')
        arch=[(54+21*np.cos(a),18+21*np.sin(a)) for a in np.linspace(2.99,.15,20)]
        parts.append(panel('wing',[(2,21),*arch,(83,21),(83,42),(78,49),(67,53),
                                   (18,53),(2,48)],39,12))
        parts.append(panel('guide',[(22,39),(76,39),(76,48),(22,48)],30.5,5.4))
        parts.append(panel('pillar',[(-10,57),(2,29),(18,44),(-5,63),(-10,63)],33,6))
        parts.append(box('lamp',(84,s*24-6,30),(85,s*24+6,37),red,.4))
    return parts
