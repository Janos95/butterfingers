"""Alligator test lead and taped lamp circuit, dimensions in mm."""
import numpy as np
from models import kit as K



def metal():
    return K.material('plating',(.65,.67,.64),.38,.72)


def clip(colour):
    m = metal()
    out=[]
    for s in (1,-1):
        # Stamped jaws with exposed serrations inside the insulated sleeves.
        outline=[(-24,0),(-23,.7),(-22,0),(-21,.7),(-20,0),(-19,.7),(-18,0),
                 (-16,1.5),(-7,2.2),(0,2),(3,4),(-8,5),(-18,4),(-24,2.6)]
        tooth=K.extrude('tooth',np.array(outline)*.001,-.0035,.0035,m)
        sleeve=[(-15,2),(-2,.3),(3,1.2),(11,4),(26,5),(28,6),(28,11),
                (25,11.5),(20,11.5),(15,11.5),(10,11.5),(4,9),(-5,6.5),(-15,5)]
        if s<0:
            sleeve=[(-15,2),(-2,.3),(3,1.2),(11,5),(20,8),(22,10),(22,15),(20,16),
                    (15,14.5),(10,13),(5,10),(-5,6.5),(-15,5)]
        handle=K.extrude('sleeve',np.array(sleeve)*.001,-.005,.005,colour)
        if s<0:
            for part in (tooth,handle):
                K.move(part,rot=(180,0,0))
        out.append(K.group('lever' if s<0 else 'fixed',[tooth,handle]))
    return out


@K.model
def red_clip():
    out=clip(K.material('insulation',(.75,.015,.02)))
    return out,dict(lever=dict(joint='hinge',axis=[0,0,1],q0=0.,limits=[0.,.36]))


@K.model
def circuit():
    dark=K.material('mat',(.037,.043,.052))
    green=K.material('board',(.37,.72,.19))
    tape=K.material('tape',(.14,.49,.66))
    white=K.material('cell',(.94,.92,.86))
    steel=metal()
    out=[K.box('mat', K.mm((-600,-520,-36)), K.mm((600,500,0)), dark),
         K.box('panel', K.mm((-300,-300,850)), K.mm((300,300,860)), K.material('light',(1,1,1),emit=15)),
         K.box('holder', K.mm((-67,64,0)), K.mm((15,104,6)), green, .001, 2),
         K.box('terminal', K.mm((-5,83.2,6)), K.mm((5,84.8,20)), steel),
         K.box('other', K.mm((-56,83,6)), K.mm((-46,85,20)), steel),
         K.box('pack', K.mm((-48,3,0)), K.mm((25,26,5)), green),
         K.box('tape', K.mm((-24,-12,.01)), K.mm((-10,119,.2)), tape),
         K.box('stripe', K.mm((-24,64,6)), K.mm((-10,104,6.2)), tape)]
    def cylinder(name,p,r,h,m,rotation=(0,0,0)):
        out.append(K.move(K.revolve(name,[(0,0),(r*.001,0),(r*.001,h*.001),(0,h*.001)],m,24),np.array(p)*.001,rotation))
    cylinder('base',(-26,84,6),7,11,steel)
    cylinder('bulb',(-26,84,17),6,9,white)
    cylinder('battery',(-37,14,12.25),7.25,50.5,white,(0,90,0))
    red=K.material('return',(.69,.02,.015))
    black=K.material('attached',(.02,.48,.25))
    for x,y,z,a,m in [(35,-2,6,-65,red),(-72,84,12,180,black),(-65,3,7,205,black)]:
        out.extend(K.move(part,(x*.001,y*.001,z*.001),(0,0,a)) for part in clip(m))
    return out
