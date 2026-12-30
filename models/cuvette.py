"""Secomam PRIM, sample bay about the optical axis. Dimensions in m."""
from models import kit as K


@K.model
def cuvette():
    clear = K.material('polystyrene',(.86,.92,.98),.12,clear=.84)
    frost = K.material('frost',(.70,.78,.83),.44,clear=.25)
    amber = K.material('sample',(.53,.18,.036),.16,clear=.32)
    parts = [K.box('sealed',(-.00625,-.00595,0),(.00625,.00595,.045),clear),
             K.box('sample',(-.005,-.005,.002),(.005,.005,.031),amber)]
    for i,y in enumerate([-.00625,.00595]):
        parts.append(K.box('matte'+str(i),(-.00625,y,0),(.00625,y+.00030,.045),frost))
    return parts


@K.model
def cuvette_meter():
    from models.room import lamps
    shell = K.material('cream',(.78,.77,.74))
    blue = K.material('cover',(.11,.135,.24))
    well = K.material('cell',(.0002,.0002,.0002),rough=1.,metal=1.)
    led = K.material('display',(.13,.21,.92),emit=.35)
    parts = []
    def block(x,X,y,Y,z,Z,m=shell,b=0):
        parts.append(K.box('body'+str(len(parts)),(x,y,z),(X,Y,Z),m,b,2))
    block(-2,2,-2,2,-.78,-.73)
    block(-.43,.38,-.33,.33,-.03,0,K.material('table',(.38,.42,.41)))
    block(-.219,.075,-.068,.184,0,.049,shell,.003)
    block(-.219,-.043,-.068,.184,.049,.105,shell,.002)
    block(-.043,.075,.075,.184,.049,.105,shell,.002)
    block(-.043,.075,-.068,-.055,.049,.105)
    block(.069,.075,-.055,.075,.049,.105)
    block(-.043,.069,.055,.075,.049,.105)
    block(-.043,-.038,-.055,.055,.049,.105)
    block(-.038,.069,.046,.055,.049,.091)
    block(-.038,.069,-.055,-.046,.049,.091)
    block(-.038,-.016,-.046,.046,.049,.091)
    block(.011,.069,-.046,.046,.049,.091)
    parts.append(K.extrude('beam',[(-.033,-.0006),(-.025,-.0006),(-.025,-.002),
                                  (-.022,0),(-.025,.002),(-.025,.0006),(-.033,.0006)],.091,.0911,blue))
    block(-.016,.011,-.046,.046,.049,.052,well)
    a = .00655
    block(-.016,-a,-.046,.046,.052,.076,well)
    block(a,.011,-.046,.046,.052,.076,well)
    block(-a,a,-.046,-a,.052,.076,well)
    block(-a,a,a,.046,.052,.059,well)
    block(-a,a,a,.046,.072,.076,well)
    block(-a,a,.010,.046,.059,.072,well)
    for x in [-a,.004]:
        block(x,x+.00255,a,.010,.059,.072,well)
    spring = K.extrude('leaf',[(.0058,.064),(.0075,.060),(.008,.060),(.008,.071),
                               (.0075,.071),(.0058,.067)],-.0039,.0039,well,axes='yzx')
    lid = K.box('lid',(-.055,-.125,0),(.055,0,.009),blue,.0015,3)
    lid.location = (.013,.065,.1051)
    block(-.196,-.061,-.04,.117,.105,.106,K.material('panel',(.53,.51,.5)),.0004)
    block(-.177,-.070,.075,.098,.106,.107,led)
    for x in range(5):
        for y in range(3):
            u,v=-.170+.021*x,-.016+.020*y
            block(u,u+.014,v,v+.010,.106,.108,blue,.0009)
    return parts+[spring,lid]+lamps([(-.3,-.2),(.29,-.18),(.1,.36)],1.55), {
        'lid':dict(joint='hinge',axis=[-1,0,0],limits=[0,2.04],q0=2.04),
        'leaf':dict(joint='slide',axis=[0,1,0],limits=[0,.0018])}
