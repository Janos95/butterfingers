"""Motorcycle drive end. mm. Draw the sprocket in XY, tip at positive Z."""
import numpy as np
from models import kit as K
from models.kit import model


def spline(r,tip,w):
    a=np.arcsin(w/r)
    return [(rho*.001*np.cos(t+u),rho*.001*np.sin(t+u))
            for t in np.arange(6)*np.pi/3
            for rho,u in [(tip,-np.arcsin(w/tip)),(tip,0),(tip,np.arcsin(w/tip)),
                          *((r,b) for b in np.linspace(a,np.pi/3-a,7))]]


def roundpart(n,r,z,h,m,x=0,y=0):
    return K.move(K.extrude(n,K.circle(.001*r,40),z*.001,h*.001,m),(.001*x,.001*y,0))


def holes(body,m):
    for side in [-1,1]:
        K.cut(body,roundpart('bolt',3.25,-12,4,m,side*15))


@model
def keeper():
    zinc=K.material('roadster_zinc',(.6,.56,.46),.28,.65)
    edge=[(-21,-5),(-19,-8),(-7,-13),(7,-13),(19,-8),(21,-5),
          (21,5),(19,8),(7,13),(-7,13),(-19,8),(-21,5)]
    plate=K.extrude('lock',np.array(edge)*.001,-.001,.001,zinc)
    K.cut(plate,K.extrude('socket',spline(7.05,8.88,2.05),-.002,.002,zinc))
    holes(plate,zinc)
    return [plate]


@model
def countershaft():
    iron=K.material('roadster_iron',(.17,.14,.11),.49,.52)
    grey=K.material('roadster_cast',(.27,.29,.32),.4,.55)
    black=K.material('roadster_chain',(.046,.044,.052),.54,.33)
    face=roundpart('sprocket',29,-7,0,iron)
    holes(face,iron)
    shaft=K.move(K.extrude('shaft',spline(6.7,8.5,1.7),.0022,.012,grey),rot=(0,0,-30))
    parts=[face,shaft,roundpart('neck',6.7,-8,2.2,grey),
           roundpart('boss',23,-19,-7,black),roundpart('case',61,-65,-17,grey,-104,0),
           roundpart('casting',54,-17,13,grey,-104,0),
           K.box('crankcase',(-.185,-.098,-.093),(.065,.093,-.019),grey,.013),
           K.box('fairing',(-.145,.064,-.052),(.24,.127,.032),black,.009)]
    for s in [-1,1]:
        parts.append(K.box('links',(0,.032*s-.004,-.009),(.26,.032*s+.004,.002),black))
        for k in range(9):
            parts.append(roundpart('roller',4,-8,2,iron,6+12*k,32*s))
    path=np.linspace(np.pi/2,np.pi*1.5,10)
    for t in path:
        parts.append(roundpart('link',5.7,-9,2,black,32*np.cos(t),32*np.sin(t)))
        parts.append(roundpart('stud',2.4,2,3,grey,32*np.cos(t),32*np.sin(t)))
    return [K.move(ob,rot=(90,0,0)) for ob in parts]
