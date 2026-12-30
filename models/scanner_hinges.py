"""Flatbed scanner with two vertical sockets and a pair of independent hinge feet."""
from models import kit as K


@K.model
def twin_scanner():
    dark = K.material('charcoal', (.105,.121,.15), .39)
    grey = K.material('trim', (.23,.25,.27), .37)
    bed = K.material('glass', (.61,.74,.74), .18, .25)
    green = K.material('on', (.32,.79,.12), .25)
    out = [K.box('printer',(-.183,-.264,0),(.183,.021,.088),dark,.007),
           K.box('platen',(-.183,-.264,.088),(.183,-.008,.117),grey,.002),
           K.box('glass',(-.151,-.242,.117),(.151,-.026,.119),bed,.001)]
    for x in (-.165,.165):
        out.append(K.box('rail',(x-.012,-.252,.117),(x+.012,-.011,.12),dark,.0007))
    for a,b in [(-.183,-.136),(-.114,.114),(.136,.183)]:
        out.append(K.box('back',(a,-.008,.088),(b,.008,.12),dark,.0006))
    out.append(K.box('rear',(-.183,.008,.088),(.183,.021,.12),dark,.001))
    out.append(K.box('panel',(.183,-.247,.016),(.217,-.031,.115),grey,.004))
    for i in range(5):
        y = -.105-i*.023
        out.append(K.box('key',(.19,y,.115),(.21,y+.014,.117),green if not i else dark,.0007))
    return out


@K.model
def twin_cover():
    dark = K.material('graphite', (.095,.107,.126), .39)
    white = K.material('white', (.91,.89,.82), .52)
    out = [K.box('cover',(-.171,-.008,.005),(.171,.008,.248),dark,.0015),
           K.box('white',(-.15,-.009,.022),(.15,-.008,.239),white,.0003)]
    joints = {}
    for name,x in [('west',-.125),('east',.125)]:
        foot = K.box(name,(-.010,-.007,-.040),(.010,.007,.0049),dark,.0004)
        foot.location = (x,0,0)
        out.append(foot)
        joints[name] = dict(joint='hinge',axis=[1.,0.,0.],limits=[-1.571,0.],q0=0.,
                            mass=.012,friction=.012,damping=.025)
    return out,joints
