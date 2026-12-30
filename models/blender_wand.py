"""Immersion blender. The six-lobed spindle can turn inside the blade attachment."""
from math import sin, cos, radians
from models import kit as K


def spline(clear=0.):
    return [((r+clear)*cos(radians(i*60+a)),(r+clear)*sin(radians(i*60+a)))
            for i in range(6) for a,r in [(-19,.004),(-11,.0058),(11,.0058),(19,.004)]]


@K.model
def wand_motor():
    red=K.material('red',(.64,.035,.028),.31)
    dark=K.material('rubber',(.047,.046,.05),.55)
    silver=K.material('trim',(.75,.75,.72),.28,.65)
    head=K.revolve('socket',[(0,-.017),(.0179,-.017),(.0179,0),(.0238,0),(.0238,.006),(0,.006)],dark,48)
    K.cut(head,K.extrude('female',spline(.00055),-.019,-.002,silver))
    out=[head,K.revolve('body',[(0,.006),(.024,.006),(.024,.091),(.019,.129),(.025,.168),(.023,.176),(0,.176)],red,48),
         K.revolve('band',[(.0239,.006),(.0241,.006),(.0241,.009),(.0239,.009)],silver),
         K.box('switch',(-.008,-.024,.106),(.008,-.018,.136),dark,.002)]
    for s in [-1,1]:
        out.append(K.box('lug',(s*.0197-.0018,-.0024,-.015),(s*.0197+.0018,.0024,-.011),dark,.00012))
    return out


@K.model
def steel_wand():
    metal=K.material('steel',(.72,.71,.69),.31,.77)
    black=K.material('grip',(.06,.055,.06),.53)
    collar=K.revolve('collar',[(.01855,-.018),(.024,-.018),(.024,0),(.01855,0)],metal,64)
    for off in [0,180]:
        for a,b,h in [(-9.5,9.5,.002),(-9.3,39.5,-.0101)]:
            angles=[radians(off+a+(b-a)*k/12) for k in range(13)]
            poly=[(r*cos(t),r*sin(t)) for r,ts in [(.02235 if h>0 else .02242,angles),(.016,angles[::-1])] for t in ts]
            K.cut(collar,K.extrude('channel',poly,-.01595 if h>0 else -.016,h,black))
    return [collar,K.revolve('sleeve',[(0,-.075),(.012,-.075),(.024,-.065),(.024,-.018),(0,-.018)],black,48),
            K.revolve('shaft',[(0,-.188),(.010,-.188),(.010,-.075),(0,-.075)],metal,36),
            K.revolve('bell',[(0,-.194),(.018,-.194),(.031,-.217),(.033,-.217),(.031,-.201),(.01,-.188),(0,-.188)],metal,48),
            K.box('knife',(-.024,-.003,-.207),(.024,.003,-.205),metal,.0003),
            K.revolve('hub',[(0,-.205),(.004,-.205),(.004,-.194),(0,-.194)],metal,24),
            K.extrude('drive',spline(),-.018,-.004,metal)],dict(drive=dict(joint='hinge',axis=[0.,0.,1.],
                    limits=[-3.14,3.14],q0=0.,mass=.009,friction=.0006,damping=.0002))
