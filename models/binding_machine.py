"""Open comb binder and a punched A4 packet with two transverse bending DOFs."""
from models import kit as K


@K.model
def comb_binder():
    dark = K.material('comb',(.045,.05,.065),.38)
    shell = K.material('shell',(.76,.74,.67),.39)
    tray = K.material('tray',(.12,.15,.23),.56)
    out = [K.box('base',(-.198,-.034,0),(.198,.156,.135),shell,.005),
           K.box('guide',(-.194,.026,.135),(.194,.152,.21),shell,.004),
           K.box('deck',(-.175,-.035,.135),(.175,.024,.14),tray),
           K.box('support',(-.087,-.21,.135),(.087,-.035,.14),tray),
           K.box('spine',(-.146,.012,.14),(.146,.016,.159),dark)]
    for j in range(-10,11):
        x = .01428*j
        out.extend([K.box('tooth',(x-.0027,-.0008,.14),(x+.0027,.0008,.163),dark,.00024),
                    K.box('back',(x-.0027,.010,.14),(x+.0027,.012,.163),dark,.0002)])
    return out


@K.model
def punched_packet():
    paper = K.material('paper',(.97,.96,.91),.8)
    out, joints = [], {}
    for i,name in enumerate(('west','middle','east'),-1):
        root = i*.04998
        lo,hi = [(-.1485,-.05005),(-.04991,.04991),(.05005,.1485)][i+1]
        part = K.box(name,(lo-root,-.204,-.002),(hi-root,.006,.002),paper)
        for j in range(i*7-3,i*7+4):
            x = .01428*j-root
            K.cut(part,K.box('punch',(x-.004,-.002,-.004),(x+.004,.002,.004),paper))
        if i:
            part.location=(root,0,0)
            joints[name] = dict(joint='hinge',axis=[0.,1.,0.],limits=[-.5,.5],q0=0.,
                                mass=.066,stiffness=.32,rest=0.,damping=.009)
        out.append(part)
    return out,joints
