"""Grinder bearing carrier. Local dimensions in mm, z zero on the joint face."""
import numpy as np
from models import kit as K
from models.kit import model


def m(p):
    return np.array(p)*.001


def box(n,a,b,c,r=0):
    return K.box(n,m(a),m(b),c,r*.001,3)


def lathe(n,profile,c,N=48):
    return K.revolve(n,m(profile),c,N)


def disk(n,r,z,t,c,x=0,y=0,N=32):
    return K.move(K.extrude(n,K.circle(r*.001,N),z*.001,(z+t)*.001,c),m((x,y,0)))


def colours():
    return (K.material('cast',(.038,.042,.049),.47,.37),
            K.material('machined',(.46,.49,.52),.32,.74))


def tooth(r1,r2,z,depth,pitch,c):
    # Taper to the inner diameter, straight flanks, narrow tooth tips.
    return K.loft('tooth',[[(r*.001*np.cos(a*pitch),r*.001*np.sin(a*pitch),.001*h)
                           for r,a in [(r1,-w),(r2,-w),(r2,w),(r1,w)]]
                           for h,w in [(z,.235),(z+depth,.12)]],c)


def drilled(n,z,h,c,r):
    plate=box(n,(-33,-33,z),(33,33,z+h),c,min(h*.31,4))
    for x in (-25,25):
        for y in (-25,25):
            K.cut(plate,disk('hole',r,z-1,h+2,c,x,y,20))
    return plate


@model
def gear_carrier():
    black,steel=colours()
    flange=drilled('plate',0,7,black,2.65)
    K.cut(flange,disk('shaft',8,-1,9,black))
    parts=[flange,lathe('collar',[(19,-5),(26,-5),(26,0),(19,0)],steel,112),
           lathe('hub',[(8,7),(24,7),(24,10),(19,13),(13,15),(8,15)],black),
           lathe('lip',[(24,7),(28,7),(28,9),(24,9)],steel)]
    wheel=[lathe('arbor',[(0,-20),(10,-20),(10,-14),(23,-14),(23,-9),
                         (15,-7),(7,-7),(7,41),(6.5,42),(0,42)],steel)]
    for i in range(24):
        wheel.append(K.move(tooth(16,23,-14,-3,np.pi/12,steel),rot=(0,0,15*i+7.5)))
    parts.append(K.group('spindle',wheel))
    return parts,dict(spindle=dict(joint='hinge',axis=[0.,0.,1.],limits=[-100.,100.],q0=0.))


@model
def gear_housing():
    black,steel=colours()
    ring=drilled('housing',-40,40,black,2.05)
    K.cut(ring,disk('bore',26.22/np.cos(np.pi/112),-36,40,black,N=112))
    K.cut(ring,K.move(disk('cross',9,-45,23,black),m((0,0,-23.5)),(0,90,0)))
    parts=[ring,box('drive',(-104,-30,-40),(-33,30,-5),black,6),
           box('rest',(-101,-34,-50),(35,34,-40),black,3)]
    pin=[lathe('shaft',[(0,-152),(6,-152),(6,-15),(0,-15)],steel)]
    for i in range(10):
        # Rotating about local Z, later turned onto X. Local -X is up.
        tip=K.loft('gear', [[m((r*np.cos(a),r*np.sin(a),z))
                    for r,a in [(6,-.14),(9,-.07),(9,.07),(6,.14)]] for z in [-23,-16]],steel)
        pin.append(K.move(tip,rot=(0,0,36*i)))
    drive=K.move(K.group('pinion',pin),rot=(0,90,0))
    drive.location=(0,0,-.0235)
    return parts+[drive],dict(pinion=dict(joint='hinge',axis=[1.,0.,0.],limits=[-100.,100.],q0=0.))


@model
def bins():
    red=K.material('parts',(.51,.032,.021),.5)
    blue=K.material('bin',(.016,.10,.39),.48)
    white=K.material('table',(.74,.72,.7),.74)
    grey=K.material('mat',(.21,.21,.22))
    parts=[box('table',(-780,-620,-35),(760,705,0),white),
           box('wall',(-800,690,0),(800,720,950),white),
           box('light',(-440,-430,1080),(430,220,1090),K.material('light',(1,.98,.96),.6,emit=11)),
           box('mat',(-190,-135,0),(130,125,2),grey,1),
           box('base',(-280,245,0),(184,423,3),red)]
    for x in [-280,-164,-48,68,184]:
        parts.append(box('divider',(x-1.5,245,3),(x+1.5,423,55),red))
    for y,h in [(245,19),(421,55)]:
        parts.append(box('rim',(-280,y,3),(184,y+2,h),red))
    b=box('blue',(190,201,0),(360,445,86),blue,6)
    K.cut(b,box('inner',(194,205,4),(356,441,90),blue,4))
    return parts+[b]
