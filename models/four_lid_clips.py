"""Square glass food tub and snap lid. Dimensions below in mm."""
from math import radians
import numpy as np
from models import kit as K


def loop(w, r, z):
    return [(x*.001, y*.001, z*.001) for x,y in K.rounded_rect((-w,-w),(w,w),r,5)]


@K.model
def square_glass_tub():
    glass = K.material('soda_lime', (.76,.9,.91), .16, clear=.83)
    profile = [(52,12,0),(55,14,2),(63,19,54),(68,22,54),(69,23,55),
               (69,23,59),(68,22,60),(60,15,60),(59,14,59),(51,11,8),(49,10,6)]
    return [K.loft('glass', [loop(*p) for p in profile], glass)]


@K.model
def four_tab_lid():
    frost = K.material('polypropylene', (.81,.88,.93), .34, clear=.47)
    white = K.material('seal', (.96,.96,.94), .52)
    red = K.material('sticker', (.97,.24,.09), .44)
    parts = [K.loft('cover',[loop(*p) for p in [(71,24,0),(72,25,1),(72,25,4),(70,23,6)]] ,frost),
             K.box('label',(-.028,.038,.006),(.028,.050,.0062),red)]
    for name,w,h,m in [('gasket',68,0,white),('register',56,-6,frost)]:
        outline = lambda a: K.rounded_rect((-a*.001,)*2,(a*.001,)*2,(a-45)*.001,5)
        ring = K.extrude(name,outline(w),h*.001-.001,.0001,m)
        parts.append(K.cut(ring,K.extrude('cut',outline(w-(8 if h==0 else 3)),-.009,.001,m)))
    joints = {}
    for i,name in enumerate(('east','north','west','south')):
        flap = K.extrude('flap',K.rounded_rect((0,-.027),(.030,.027),.004,4),-.002,.002,frost,.0007,2)
        tooth = K.extrude('hook',[(.015,-.002),(.015,-.007),(.017,-.007),(.022,-.002)],-.020,.020,frost,.0004,2,axes='xzy')
        tab = K.group(name,[flap,tooth])
        tab.location = [(.072,0),(0,.072),(-.072,0),(0,-.072)][i]+(.002,)
        tab.rotation_euler.z = radians(i*90)
        joints[name] = dict(joint='hinge',axis=[0.,1.,0.],limits=[radians(-40),radians(91)],q0=radians(42 if i%2==0 else 20))
        parts.append(tab)
    return parts,joints
