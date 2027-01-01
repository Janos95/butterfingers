"""Assembled lower body, four free wheels and a removable shell. mm."""
import numpy as np
from models import kit as K




def hole(body,x,mat):
    K.cut(body,K.move(K.extrude('fixing',K.circle(.0045,24),.030,.060,mat),(x*.001,0,0)))


@K.model
def roadster():
    cocoa=K.material('roadster_brown',(.185,.058,.026),.31)
    black=K.material('roadster_rubber',(.024,.024,.026),.64)
    red=K.material('roadster_hub',(.69,.017,.022),.32)
    grey=K.material('roadster_rim',(.6,.62,.63),.28,.56)
    yellow=K.material('roadster_sill',(.98,.54,.022),.29)
    motor=K.box('motor', K.mm((23,-27,14)), K.mm((75,27,46)), cocoa, .0018)
    hole(motor,33,cocoa)
    parts=[K.box('chassis', K.mm((-79,-29,7)), K.mm((79,29,17)), black, .003),motor,
           K.box('seat', K.mm((-49,-28,15)), K.mm((15,28,28)), cocoa, .003),
           K.box('dash', K.mm((-44,-26,27)), K.mm((-37,26,42)), cocoa, .002),
           K.box('back', K.mm((-6,-26,26)), K.mm((12,26,38)), cocoa, .002)]
    joints={}
    for s in [-1,1]:
        sign=lambda y: y if s>0 else -y
        parts.append(K.box('step', K.mm((-34,min(sign(27),sign(44)),6)), K.mm((34,max(sign(27),sign(44)),19)), yellow, .002))
        for x in (-54,54):
            def disc(n,r,h,m):
                return K.move(K.extrude(n,K.circle(.001*r,48),-.001*h,.001*h,m),rot=(90,0,0))
            n='wheel'+str(len(joints))
            w=K.group(n,[disc('tire',18,7,black),disc('rim',11,7.2,grey),disc('cap',7,7.7,red)])
            w.location=(x*.001,.038*s,.018)
            parts.append(w)
            joints[n]=dict(joint='hinge',axis=[0.,1.,0.],limits=[-100.,100.],q0=0.)
    return parts,joints


@K.model
def sky_shell():
    blue=K.material('roadster_turquoise',(.025,.44,.72),.23)
    red=K.material('roadster_lamps',(.7,.022,.014),.23)
    deck=K.box('deck', K.mm((19,-39,46)), K.mm((84,39,55)), blue, .0016)
    hole(deck,33,blue)
    parts=[deck,K.box('tail', K.mm((76,-34,21)), K.mm((84,34,48)), blue, .0018),
           K.box('front', K.mm((19,-27,38)), K.mm((22,27,48)), blue, .0004),
           K.box('window', K.mm((-10,-36,57)), K.mm((-5,36,63)), blue, .0016)]
    for s in [-1,1]:
        def panel(n,p,y,w):
            return K.extrude(n,K.mm(p),.001*(s*y-w/2),.001*(s*y+w/2),blue,axes='xzy')
        arch=[(54+21*np.cos(a),18+21*np.sin(a)) for a in np.linspace(2.99,.15,20)]
        parts.append(panel('wing',[(2,21),*arch,(83,21),(83,42),(78,49),(67,53),
                                   (18,53),(2,48)],39,12))
        parts.append(panel('guide',[(22,39),(76,39),(76,48),(22,48)],30.5,5.4))
        parts.append(panel('pillar',[(-10,57),(2,29),(18,44),(-5,63),(-10,63)],33,6))
        parts.append(K.box('lamp', K.mm((84,s*24-6,30)), K.mm((85,s*24+6,37)), red, .0004))
    return parts
