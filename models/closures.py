"""Threaded closures and a spring-loaded centre contact, dimensions in metres."""
from models import kit as K


@K.model
def socket_contact():
    brass = K.material('contact', (.86,.55,.19), .3,.7)
    pad = K.revolve('pad', [(0,.019),(.005,.019),(.005,.01985),(.00485,.020),(0,.020)], brass,32)
    return [pad], dict(pad=dict(joint='slide',axis=[0.,0.,-1.],limits=[0.,.0015],q0=0.,
                               mass=.002,stiffness=2000.,damping=1.,friction=0.,mu=.2))
