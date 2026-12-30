"""Wheelless backhoe, bucket and uninstalled parts. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.breaker_rail import block


def side(name,p,x0,x1,m):
    return K.extrude(name,np.array(p)*.001,x0*.001,x1*.001,m,axes='yzx')


def disc(name,y,z,r,x0,x1,m):
    return side(name,np.array(K.circle(r,32))+[y,z],x0,x1,m)


def eye(name,y,z,x0,x1,m):
    p=disc(name,y,z,7.2,x0,x1,m)
    K.cut(p,disc('bore',y,z,3.35,x0-1,x1+1,m))
    return p


def colours():
    return K.material('yellow',(.98,.65,.05),.43),K.material('charcoal',(.095,.085,.11)),K.material('grey',(.47,.47,.5))


@model
def backhoe_scoop():
    yellow,_,_=colours()
    # Axis through the lug is local X. Open edge of the scoop faces -y.
    p=[(-19,16),(8,16),(15,20),(19,28),(19,47),(-19,47),(-19,44),(16,44),(16,29),(13,22),(7,19),(-19,19)]
    cheeks=p[:6]
    parts=[side('shell',p,-31,31,yellow),side('left',cheeks,-34,-31,yellow),side('right',cheeks,31,34,yellow)]
    for x in (-22,-7,7,22):
        parts.append(block('rib',(x-1,19,28),(x+1,21,47),yellow))
        parts.append(block('tooth',(x-3,-23,16),(x+3,-19,19),yellow))
    lug=eye('lug',0,0,-3.8,3.8,yellow)
    K.join(lug,block('neck',(-3.8,-5,4),(3.8,5,16),yellow))
    return parts+[lug]


@model
def backhoe():
    y,k,g=colours()
    pieces=[block('frame',(-24,-20,0),(24,128,17),k,2),
            block('hood',(-30,-24,17),(30,39,43),y,4),
            block('step',(-29,39,17),(29,105,25),g,1)]
    for s in (-1,1):
        a,b=sorted((s*8,s*16))
        pieces.append(block('support',(a,-12,43),(b,12,62),y,2))
    pieces.append(disc('bolt',0,56,4,-19,19,g))
    # Root axis at (0, 0, 56). The elbow was tightened before this step.
    arm=[side('arm',[(-6,52),(7,58),(-51,106),(-57,128),(-71,128),(-64,98)],-7,7,k)]
    for x0,x1 in [(-11,-4.25),(4.25,11)]:
        ear=eye('ear',-64,143,x0,x1,k)
        K.join(ear,block('fork',(x0,-69,127),(x1,-59,139),k))
        arm.append(ear)
    arm.append(block('root',(-11,-71,124),(11,-57,130),k))
    boom=K.move(K.group('boom',arm),(0,0,-.056))
    boom.location.z=.056
    return pieces+[boom],dict(boom=dict(joint='hinge',axis=[1,0,0],limits=[-.6,.65],q0=0.))


@model
def backhoe_cab():
    y,k,g=colours()
    return [block('base',(-28,-27,0),(28,27,7),y,2),block('canopy',(-23,-20,7),(23,20,39),k,5)]


@model
def backhoe_tire():
    y,k,g=colours()
    rim=K.revolve('tire',[(.014,0),(.021,0),(.023,.002),(.023,.016),(.021,.018),(.014,.018)],k,32)
    hub=K.revolve('hub',[(.0035,.001),(.014,.001),(.014,.017),(.0035,.017)],y,32)
    return [rim,hub]


@model
def digger_pin():
    _,_,g=colours()
    return [disc('head',0,0,5.3,-15,-12,g),disc('shaft',0,0,3,-12,16,g)]
