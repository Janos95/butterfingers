"""HiFi-UMI-2K dressing table 0025/504. Closed solids for both render and contact."""
import numpy as np
from models import kit as K
from models.kit import model
from models.furniture import _dense


def grip(name,lo,hi,mat,r):
    obj=K.box(name,lo,hi,mat,r,2)
    _dense(obj,lo,hi,.0045)
    return obj


@model
def vanity_compact():
    black=K.material('lacquer',(.014,.013,.016),.26)
    gold=K.material('gold',(.84,.63,.31),.28,.5)
    case=grip('compact',(-.0392,-.0392,0),(.0392,.0392,.018),black,.004)
    K.paint(case,gold,lambda p,n: p.z>.0178 and .030<max(abs(p.x),abs(p.y))<.034)
    return [case]


@model
def eyeshadow_case():
    case=K.revolve('shadow',[(0,0),(.026,0),(.0279,.0015),(.0279,.005),(.0279,.01),
                              (.0279,.014),(.026,.015),(.024,.015),(.024,.014),(0,.014)],
                   K.material('rim',(.028,.015,.013)),48)
    for i,c in enumerate([(.67,.46,.42),(.88,.73,.63),(.49,.29,.25)]):
        arc=np.linspace(i*2*np.pi/3+.04,(i+1)*2*np.pi/3-.04,15)
        K.paint(case,K.material('powder'+str(i),c),lambda p,n: abs(p.z-.014)<.00001 and
                arc[0] < np.arctan2(p.y,p.x)%(2*np.pi) < arc[-1] and n.z>.95)
    return [case]


@model
def vanity_lipstick():
    body=grip('lipstick',(-.01235,-.040,0),(.01235,.040,.0247),K.material('black',(.013,.011,.016),.27),.003)
    K.paint(body,K.material('band',(.85,.64,.33),.32,.48),lambda p,n: .003< p.y <.007)
    return [body]


@model
def eyeliner():
    wood=K.material('liner',(.041,.020,.017),.36)
    shaft=K.revolve('pencil',[(0,-.065),(.0042,-.065)]+[(.0048,z) for z in np.linspace(-.064,.064,29)]+[(.0042,.065),(0,.065)],wood,24)
    K.paint(shaft,K.material('cap',(.12,.067,.045)),lambda p,n:p.z>.038)
    return [K.move(shaft,(0,0,.0048),(-90,0,0))]


@model
def vanity_cosmetics():
    ivory=K.material('ivory',(.87,.83,.77))
    table=K.box('top',(.22,-.48,-.035),(.755,.48,0),ivory,.004)
    _dense(table,(.22,-.48,-.035),(.755,.48,0),.12)
    shelf=[(.575,-.35),(.74,-.35),(.74,.35),(.575,.35)]
    shelf += [(.575+.022*(1-(y/.35)**2),y) for y in np.linspace(.32,-.32,17)]
    return [table,K.extrude('shelf',shelf,.081,.093,ivory,.001),
            K.box('back',(.735,-.35,.093),(.755,.35,.66),ivory,.003),
            K.box('wall',(.85,-1,-.8),(.88,1,1.5),ivory),
            K.box('light',(-.1,-.44,1.1),(.72,.44,1.15),K.material('panel',(1,1,1),emit=11)),
            K.box('planter',(.624,-.314,.093),(.73,-.188,.21),K.material('cream',(.78,.71,.5)),.012),
            *[K.box('drawer',(.607,y-.074,0),(.736,y+.074,.081),ivory,.004) for y in [-.273,.273]],
            *[K.box('knob',(.587,y-.009,.03),(.607,y+.009,.05),K.material('brass',(.65,.48,.24)),.005) for y in [-.273,.273]]]
