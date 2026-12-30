"""Threaded closures and a spring-loaded centre contact, dimensions in metres."""
from models import kit as K
from models.threads import ridge


@K.model
def socket_contact():
    brass = K.material('contact', (.86,.55,.19), .3,.7)
    pad = K.revolve('pad', [(0,.019),(.005,.019),(.005,.01985),(.00485,.020),(0,.020)], brass,32)
    return [pad], dict(pad=dict(joint='slide',axis=[0.,0.,-1.],limits=[0.,.0015],q0=0.,
                               mass=.002,stiffness=2000.,damping=1.,friction=0.,mu=.2))


@K.model
def thread_jar(sectors=48):
    glass = K.material('glass',(.88,.96,.91),.2,clear=.9)
    body = K.revolve('jar',[(0,0),(.031,0),(.033,.002),(.033,.059),(.031,.062),
                            (.025,.065),(.025,.081),(.022,.081),(.022,.064),
                            (.030,.058),(.030,.004),(0,.004)],glass,sectors)
    return [body,ridge('thread',.025,.0014,.0022,.004,2.5,0,.068,glass,per_turn=sectors,face=.081)]


@K.model
def thread_lid(sectors=48):
    black = K.material('black',(.035,.038,.042),.36)
    body = K.revolve('lid',[(.0269,-.015),(.029,-.015),(.029,.0015),(.028,.0025),
                            (0,.0025),(0,0),(.0269,0)],black,sectors)
    return [body,ridge('thread',.0269,-.0014,.0022,.004,2,0,-.011,black,per_turn=sectors)]
