"""Y peeler with swivelling blade and translucent snap-on guard."""
from models import kit as K


@K.model
def swing_peeler():
    black=K.material('handle',(.065,.068,.08),.51)
    steel=K.material('metal',(.75,.74,.72),.24,.75)
    handle=K.extrude('handle',K.rounded_rect((.032,-.015),(.146,.015),.014),-.0075,.0075,black,.002)
    K.cut(handle,K.move(K.revolve('eye',[(0,-.009),(.005,-.009),(.005,.009),(0,.009)],steel,24),(.133,0,0)))
    fork=[(-.003,.0235),(.022,.0235),(.041,.007),(.052,.011),(.026,.0285),(-.003,.0285)]
    out=[handle]
    for s in (-1,1):
        out.append(K.extrude('fork',[(x,s*y) for x,y in fork[::s]],-.005,.005,black,.0008))
        out.append(K.move(K.revolve('pin',[(0,-.004),(.0014,-.004),(.0014,.004),(0,.004)],steel,24),
                          (0,.025*s,0),(90,0,0)))
    blade=K.box('blade',(-.00075,-.0225,-.005),(.00075,.0225,.005),steel,.00014)
    K.cut(blade,K.box('slot',(-.002,-.018,-.0015),(.002,.018,.0015),black))
    return out+[blade],dict(blade=dict(joint='hinge',axis=[0.,1.,0.],limits=[-.31,.31],q0=0.,
                                          mass=.0035,friction=.0008,damping=.0003))


@K.model
def peel_shield():
    plastic=K.material('clear',(.63,.83,.90),.31,clear=.61)
    edge=K.material('lip',(.48,.69,.77),.4,clear=.38)
    out=[K.box('back',(-.005,-.021,-.0075),(-.0039,.021,.0075),plastic,.00028),
         K.box('stop',(-.0039,-.021,-.0051),(-.0011,.021,.0051),plastic,.00012)]
    joints={}
    for s in (-1,1):
        out.append(K.box('pad',(-.0039,-.012,s*.00632-.00118),(.0018,.012,s*.00632+.00118),plastic,.00022))
        for t in (-1,1):
            name=('upper' if s>0 else 'lower')+('A' if t>0 else 'B')
            # A 5 mm cantilever flexes outward as the ramp passes the cutting edge.
            outline=[(0,-.00062),(.00485,-.00062),(.00508,-.00135),(.00565,-.00135),
                     (.0072,-.00015),(.0072,.00062),(0,.00062)]
            part=K.extrude(name,[(x,s*z) for x,z in outline[::s]],-.0037,.0037,edge,.00009,axes='xzy')
            part.location=(-.00375,t*.0168,s*.006)
            out.append(part)
            joints[name]=dict(joint='hinge',axis=[0.,-float(s),0.],limits=[0.,.22],q0=0.,mass=.00025,
                              friction=.00001,stiffness=.011,damping=.00004,rest=0.)
    return out,joints
