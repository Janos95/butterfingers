"""Open pellet firebox and slotted baffle. Coordinates in the baffle plane."""
import numpy as np
from models import kit as K
from models.furniture import _dense
from models.kit import model


@model
def stove_baffle():
    stone=K.material('baffle',(.38,.31,.245),.79)
    outline=[(0,-.11),(.086,-.11),(.16,-.075),(.16,.075),(.086,.11),(0,.11)]
    plate=K.extrude('plate',outline,0,.008,stone,.0006,2)
    for y in [-.046,0,.046]:
        K.cut(plate,K.extrude('vent',K.rounded_rect((.137,y-.014),(.142,y+.014),.002,4),-.002,.012,stone))
    _dense(plate,(0,-.110,0),(.16,.110,.008),(.009,.012,.010))
    return [plate]


@model
def pellet_firebox():
    steel=K.material('frame',(.072,.066,.06),.44,.36)
    ash=K.material('ash',(.51,.43,.38),.85)
    bricks=K.material('lining',(.42,.33,.26),.86)
    def box(name,a,b,m=steel):
        return K.box(name,np.array(a)*.001,np.array(b)*.001,m)
    parts=[box('floor',(-46,-147,-262),(203,147,-247)),box('roof',(-46,-147,113),(203,147,129)),
           box('lintel',(-46,-147,83),(-35,147,113)),box('lip',(-46,-147,-247),(-35,147,-179))]
    back=box('back',(163,-147,-247),(190,147,113),ash)
    K.cut(back,K.move(K.revolve('flue',[(0,0),(.033,0),(.033,.060),(0,.060)],steel,36),(.15,0,-.143),(0,90,0)))
    parts.extend([back,box('duct',(190,-147,-247),(204,147,113))])
    for s in [-1,1]:
        def side(name,xy,z,h,m):
            return K.extrude(name,[(x*.001,s*y*.001) for x,y in xy[::s]],z*.001,h*.001,m)
        parts.append(side('wall',[(-46,112.5),(86,112.5),(163,76.1),(163,147),(-46,147)],-247,113,steel))
        parts.append(side('lining',[(-36,101),(86,101),(163,64.6),(163,76.1),(86,112.5),(-36,112.5)],-247,0,bricks))
        parts.append(side('cheek',[(-46,101),(-36,101),(-36,112.5),(-46,112.5)],-247,83,ash))
    pot=box('brazier',(39,-57,-247),(148,57,-190),bricks)
    K.cut(pot,box('well',(47,-49,-239),(140,49,-178)))
    parts.append(pot)
    return parts


@model
def firebox_base():
    x=np.array([-.092,.156])
    h=.317-.262/np.cos(np.radians(10))-x*np.tan(np.radians(10))
    return [K.extrude('plinth',[(x[0],0),(x[1],0),(x[1],h[1]),(x[0],h[0])],-.147,.147,
                      K.material('plinth',(.10,.09,.09)),axes='xzy')]
