"""Marius stool in assembly. 19 mm tubes, 25 mm flattened waist and M6 fastener."""
from models import kit as K
from models.kit import model
from models.metric_thread import metric_stud

@model
def cross(upper=False):
    m=K.material('enamel',(.78,.81,.84),.34,.17)
    z=.409 if upper else .3998
    bar=K.box('lap',(-.025,-.0125,z),(.025,.0125,z+.009),m,.0007)
    K.cut(bar,K.extrude('clearance',K.circle(.00345,32),z-.001,z+.010,m))
    parts=[bar]
    for s in (-1,1):
        curve=[(.019,.409),(.12,.409),(.139,.408),(.148,.403),(.153,.395),(.155,.385),(.187,.012)]
        parts.append(K.sweep('tube',[(x*s,0,h) for x,h in curve],K.circle(.0095,16),m,up=(0,1,0)))
        parts.append(K.move(K.revolve('foot',[(0,0),(.010,0),(.010,.019),(0,.019)],K.material('foot',(.08,.08,.08)),16),(.187*s,0,0)))
    return parts

@model
def cross_bolt():
    m=K.material('steel',(.47,.51,.54),.35,.8)
    return [K.extrude('hex',K.circle(.0057735,6),-.004,0,m,.0002,2),*metric_stud(length=.030)]

@model
def cross_desk():
    return [K.box('floor',(-1.7,-1.7,-.8),(1.7,1.7,-.75),K.material('floor',(.24,.26,.28))), K.box('top',(-.44,-.44,-.035),(.44,.44,0),K.material('oak',(.41,.28,.17)),.005),
            K.box('lamp',(-.45,-.59,1.3),(.45,.1,1.32),K.material('light',(1,.97,.94),emit=10))]
