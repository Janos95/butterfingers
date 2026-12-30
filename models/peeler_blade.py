"""Two pivoting flexures and a loose swivelling blade. mm."""
import numpy as np
from models import kit as K
from models.kit import model


@model
def swivel():
    steel=K.material('roadster_cut',(.49,.54,.56),.29,.68)
    edge=K.subdivide(K.rounded_rect((-.0045,-.0215),(.0045,.0215),.0008),.0018)
    strip=K.extrude('strip',edge,-.00085,.00085,steel)
    K.cut(strip,K.box('slot',(-.001,-.017,-.002),(.001,.017,.002),steel))
    pins=[K.move(K.extrude('pin',K.circle(.00085,24),.020,.02365,steel),rot=(s*90,0,0)) for s in (-1,1)]
    return [strip,*pins]


@model
def peeler_fork():
    green=K.material('roadster_green',(.47,.72,.015),.32)
    outline=K.subdivide(K.rounded_rect((.044,-.014),(.159,.014),.009),.004)
    handle=K.extrude('handle',outline,0,.022,green,.002)
    K.cut(handle,K.move(K.extrude('loop',K.circle(.005,16),-.001,.025,green),(.148,0,0)))
    parts=[handle,K.box('neck',(.042,-.015,.012),(.067,.015,.025),green,.003)]
    joints={}
    for s,n in [(1,'back'),(-1,'front')]:
        profile=np.array([(22,-6),(28,-6),(28,7),(25,7),(22,1.45)])*.001
        profile[:,0]=(profile[:,0]-.013)*s
        eye=K.extrude('eye',profile,-.056,-.044,green,axes='yzx')
        K.cut(eye,K.move(K.extrude('bearing',K.circle(.0012,32),-.021,.021,green),(-.050,0,0),(90,0,0)))
        shape=np.array([[-45,9],[-35,9],[-21,6],[-11,1],[0,-5],[4,-1],[-8,6],[-20,11],[-34,14],[-45,14]])*.001
        shape[:,1]*=s
        arm=K.group(n,[eye,K.extrude('prong',shape,-.005,.005,green)])
        arm.location=(.050,.013*s,.021)
        parts.append(arm)
        joints[n]=dict(joint='hinge',axis=[0.,0.,-s],limits=[-.009,.12],q0=0.)
    return parts,joints
