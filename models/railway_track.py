"""R2 track and turnout. Dimensions in mm."""
import numpy as np
from models import kit as K
from models.kit import model
from models.room import lamps


def mm(x):
    return np.asarray(x,float)*.001


def pt(s,x,z):
    a = s/422
    return [422-(422-x)*np.cos(a), (422-x)*np.sin(a), z]


def arc(n,section,a,b,m):
    steps = max(3,int(abs(b-a)/5))
    return K.loft(n, [mm([pt(s,x,z) for x,z in section]) for s in np.linspace(a,b,steps+1)],m)


def block(n,x,y,z,X,Y,Z,m):
    return K.box(n,mm([x,y,z]),mm([X,Y,Z]),m)


def track(fixed):
    ties = K.material('sleepers',(.21,.19,.18))
    nickel = K.material('nickel silver',(.79,.76,.70),.36,.72)
    road = K.material('ballast',(.51,.50,.50),.86)
    clip = K.material('connector',(.36,.35,.34))
    sign = 1 if fixed else -1
    a,b = (11,221) if fixed else (-221,-11)
    parts=[arc('bed',[(-19,0),(19,0),(19,3.5),(16,5.6),(-16,5.6),(-19,3.5)],a,b,road)]
    # Inner face of first 11 mm is open for the opposite tab.
    def end(x,X,y,Y,z,Z,mat):
        x,X=sorted([x*-sign,X*-sign])
        y,Y=sorted([y*sign,Y*sign])
        parts.append(block('end',x,y,z,X,Y,Z,mat))
    end(-19,11.4,.1,11,0,3.5,road)
    end(14.2,19,.1,6.55,0,3.5,road)
    end(15.6,19,6.55,11,0,3.5,road)
    end(-16,16,.1,11,3.5,5.6,road)
    for s in sign*np.arange(3,220,7.35):
        parts.append(arc('tie',[(-15.5,5.6),(15.5,5.6),(15.5,7.2),(-15.5,7.2)],s-1.5,s+1.5,ties))
    section = [(-.78,0),(.78,0),(.78,.35),(.21,.35),(.21,1.9),(.45,1.9),(.45,2.5),
               (-.45,2.5),(-.45,1.9),(-.21,1.9),(-.21,.35),(-.78,.35)]
    for centre in (-8.7,8.7):
        parts.append(arc('rail',[(centre+x,z+7.46) for x,z in section], min(a,0),max(b,0),nickel))
    # Sleeves alternate. Web passes through the gap in the upper flanges.
    x=sign*8.7
    sleeve=[(-1.22,-.26),(1.22,-.26),(1.22,.78),(.49,.78),(.49,.56),(1.02,.56),
            (1.02,-.06),(-1.02,-.06),(-1.02,.56),(-.49,.56),(-.49,.78),(-1.22,.78)]
    parts.append(K.extrude('sleeve',mm([(x+u,7.46+v) for u,v in sleeve]),-.0069,.0069,nickel,axes='xzy'))
    for c in (-8.7,8.7):
        parts.append(arc('seat',[(c-1,7.2),(c+1,7.2),(c+1,7.46),(c-1,7.46)],a,b,ties))
    if fixed:
        # The neighbouring approach starts before this end and joins the through line.
        def spur(name,section,mat):
            return K.loft(name,[mm([pt(s,x-45*((197-max(0,s))/197)**1.55,z) for x,z in section])
                                for s in np.linspace(-36,195,58)],mat)
        parts.append(spur('ballast',[(-18,0),(18,0),(18,5.6),(-18,5.6)],road))
        for s in np.arange(-32,181,7.35):
            c=-45*((197-max(0,s))/197)**1.55
            parts.append(arc('tie',[(c-15,5.6),(c+15,5.6),(c+15,7.2),(c-15,7.2)],s-1.5,s+1.5,ties))
        for c in (-8.7,8.7):
            parts.append(spur('branch',[(c+x,z+7.45) for x,z in section],nickel))
    outline=[(12.55,-1),(13.9,-1),(13.9,6.8),(14.65,7),(14.65,7.65),(13.7,9.1),(12.55,9.1)]
    tab=K.extrude('tongue',mm([(x*sign,-y*sign) for x,y in outline]),.00038,.00312,clip)
    return parts+[tab],dict(tongue=dict(joint='slide',axis=[-float(sign),0.,0.],limits=[0.,.00093],q0=0.))


@model
def curved_track():
    return track(False)


@model
def railway_switch():
    return track(True)


@model
def railway_layout():
    white=K.material('layout',(.81,.81,.83))
    return [block('table',-600,-500,-38,600,565,0,white),block('wall',-1200,565,-200,1200,585,1300,white),
            *lamps([(-.36,-.23),(.31,.21)],.84)]
