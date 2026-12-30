"""Nesting lunch tins. The two long clasps hang from short over-centre levers.
What stands on a rim of the same width is bevelled by .8 mm: with both walls in one line the rim touched the wall above it from all sides, the engine took that for a tight
fit, and every tick in which a hand pressed took it 10 times as many steps."""
from models import kit as K
from math import cos,sin,pi


@K.model
def lunch_tier(base=False):
    pink=K.material('coral',(.85,.116,.19),.38)
    lower=[(0,0),(.062,0),(.062,.018),(.071,.018),(.071,.019)] if base else [(0,-.005),(.066,-.005),(.066,0),(.070,0)]
    return [K.revolve('cup',lower+[(.070,.044),(.072,.044),(.072,.05),(.068,.05),
                    (.068,.006),(0,.006)],pink,48)]


@K.model
def lunch_insert():
    white=K.material('ivory',(.94,.93,.86),.42)
    return [K.revolve('insert',[(0,-.005),(.066,-.005),(.066,0),(.0712,0),(.072,.0008),(.072,.012),
                                (.069,.012),(.069,.004),(0,.004)],white,48)]


@K.model
def lunch_top():
    pale=K.material('white',(.92,.91,.84),.39)
    pink=K.material('pink',(.86,.125,.205),.38)
    out=[K.revolve('lid',[(0,-.003),(.067,-.003),(.067,0),(.0712,0),(.072,.0008),(.072,.006),(.062,.011),(0,.011)],pink,48),
         K.revolve('trim',[(.0715,.001),(.0728,.001),(.0728,.005),(.0715,.005)],pale,48)]
    joints={}
    for s,name in [(-1,'west'),(1,'east')]:
        # Outward is +angle on both sides. At 0 the lever points up and the hook lies under the base.
        pivot=.076*s
        out.append(K.box('lug',(pivot-.005,-.013,.001),(pivot+.005,.013,.007),pink,.0008))
        lever=K.box(name,(-.0025,-.011,0),(.0025,.011,.024),pale,.00065)
        lever.location=(pivot,0,.006)
        out.append(lever)
        joints[name]=dict(joint='hinge',axis=[0.,float(s),0.],q0=1.10,limits=[-.075,1.10],
                          mass=.004,damping=.0004,friction=.003)
        # Relative to the upper pivot. The lower lip is 7 mm deep.
        profile=[(-.002,0),(-.002,-.161),(-.010,-.161),(-.010,-.1645),(.002,-.1645),(.002,0)]
        bar=K.extrude(name+'Bar',[(s*x,z) for x,z in profile[::s]],-.012,.012,pale,.00035,axes='xzy')
        bar.location=(pivot,0,.016)
        out.append(bar)
        joints[name+'Bar']=dict(joint='hinge',on=name,axis=[0.,float(s),0.],q0=-1.10,
              limits=[-1.62,.15],mass=.015,damping=.002,friction=.003)
    # Two white bails together in the raised position at pickup.
    for s,name in [(-1,'front'),(1,'back')]:
        arc=[pi*k/24 for k in range(25)]
        border=[(r*cos(a),.034*sin(a)*r/.061) for r,aa in [(.061,arc),(.054,arc[::-1])] for a in aa]
        handle=K.extrude(name,border,-.0025,.0025,pale,.00035,axes='xzy')
        handle.location=(0,s*.004,.012)
        out.append(handle)
        joints[name]=dict(joint='hinge',axis=[-float(s),0.,0.],limits=[0.,1.53],q0=0.,
                          mass=.009,damping=.001,friction=.006)
    return out,joints
