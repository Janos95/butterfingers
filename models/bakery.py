"""Miniature imitation breads, lacquer plate and stainless serving tongs."""
import numpy as np
from models import kit as K


@K.model
def bakery_tongs():
    steel = K.material('brushed', (.75, .76, .78), .32, .72)
    def leg(s, name):
        # Through the folded spring, broad grip and flared end. Millimetres.
        rings = []
        for y, x, t, w in [(2, 4, 1, 11), (75, 8, 1.3, 11),
                           *[(y, 10-(y-85)*.125, 2, 12) for y in range(85,121,5)],
                           (134, 5, 1.4, 10), (157, 7, 1.4, 10),
                           (167, 7, 1.6, 13), (196, 3.37, 1.6, 13),
                           (202, 2.62, 1.6, 10), (205, 2.25, 1.6, 5)]:
            rings.append([(s*x*.001+u*.001, y*.001, .013+v*.001)
                          for u,v in [(side*t, side*w*i/3) for side in (1,-1) for i in range(-3,4)]])
        return K.loft(name, rings, steel)
    pin = K.extrude('bend', K.circle(.005, 18), 0, .026, steel)
    return [pin, leg(-1,'left'), leg(1,'right')], dict(
        right=dict(joint='hinge', axis=[0.,0.,-1.], limits=[0., .52], q0=.52))


@K.model
def red_bakery_plate():
    return [K.revolve('plate', [(0,.003),(.081,.003),(.083,0),(.089,0),(.091,.003),
                                (.120,.008),(.134,.015),(.135,.018),(.133,.020),
                                (.130,.020),(.117,.014),(.100,.010),(0,.010)],
                      K.material('oxblood',(.50,.065,.08),.24),72)]


@K.model
def bakery_roll(kind=0):
    # Cross sections along the long axis. The moulded toys have flat bases.
    length, width, high, colour = [
        (101, 56, 39, (.91,.52,.12)), (85, 51, 46, (.43,.24,.15)),
        (110, 47, 39, (.96,.74,.36)), (86, 49, 39, (.97,.68,.57)),
        (148, 54, 49, (.86,.42,.10)), (135, 48, 42, (.91,.56,.17)),
        (162, 54, 24, (.97,.77,.49))][kind]
    rings = []
    for y in np.linspace(-1,1,25):
        f = (.08+.92*(1-y**4))**.42
        wave = np.cos((5 if kind==4 else 4)*np.pi*y)
        a = (1+.056*wave) if kind in (4,5) else 1
        dx = .065*width*np.sin(4*np.pi*y) if kind==5 else 0
        rings.append([(.001*(dx+x*width*.5*f*a), y*length*.0005,
                       high*.001*(.45+(.55*z*(a if z>0 else 1) if z>0 else max(-.45,.62*z))*f))
                      for x,z in K.circle(1,20)])
    ob = K.loft('roll', rings, K.material('crust',colour,.58))
    pale = K.material('crumb', tuple(.53+.47*c for c in colour))
    K.paint(ob, pale, lambda p,n: p.z<high*.00023)
    if kind in (0,2,4,5,6):
        K.paint(ob, K.material('score', (.99,.79,.44)), lambda p,n:
                n.z>.52 and np.cos(2*np.pi*(p.y*1000/length*4+p.x*9))<-.72)
    return [ob]
