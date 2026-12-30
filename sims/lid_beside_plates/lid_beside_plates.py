"""Source: https://hd-epic.github.io/ (dataset) | 698.2–709.0 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240204-145458, CC BY-NC 4.0, 698.2–709.0 s.
Native 1408 frames, sampled 4 Hz from 694 s, turned 90 degrees.
#17 lid 192 px vs basket 570 px and pan 192 px, #43 plate spacing
~28 px vs 540 px drawer. Tines behind the hand are hidden, so
estimate pitch 28 mm from plates. Assume basket 500 mm, plate 250 mm,
lid 172 mm. #60 shows knob towards plates, tray
front set back. Rack heights, knob, underside and masses estimated.
Basket and seated plates fixed, rectangular rack wires, rigid sieve.
"""
import numpy as np
from engine.materials import loose


def yaw(a):
    c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


def pt(x,y,z):
    return (np.array([-.031,.076,.08203])+yaw(-10)@np.array([x,y,z])*.001).tolist()


scene=dict(task='lid_beside_plates',hands=2,head=[0,-.58,.62],exposure=.56,
           title='Stand the glass lid in the rack beside the blue-rimmed plates, knob toward the plates. Leave the baking tray set back behind the lid, resting on its supports with the inverted pan and strainer still on top. Release everything.',
           objects=[dict(name='lid',model='dish_glass_lid',at=[-.078,-.126,.00404],**loose('metal',.175)),
                    dict(name='tray',model='oven_sheet',at=pt(0,0,0),yaw=-10,**loose('metal',.28)),
                    dict(name='pan',model='dish_pan',at=pt(-60,10,3.05),**loose('metal',.36)),
                    dict(name='sieve',model='dish_sieve',at=pt(80,34,3.05),yaw=-20,**loose('metal',.082)),
                    dict(name='basket',model='lower_rack',at=[0,0,0])],
           views=[dict(eye=(.045,-.596,.642),target=(0,0,.071),fov=51)])


def success(r):
    A,p=r.frame('lid')
    B,t=r.frame('tray')
    u,v=[B.T@(r.frame(n)[1]-t) for n in ['pan','sieve']]
    return dict(upright=A[0,2]>.94,slotted=.078<p[0]<.115 and -.138<p[1]<-.086 and .074<p[2]<.092,
                supported=abs(t[2]-.082)<.003 and B[2,2]>.998 and abs(t[0]+.031)<.053 and .086<=t[1]<.148,
                pan=abs(u[0])<.079 and abs(u[1])<.037 and abs(u[2]-.003)<.004 and r.tilt('pan')<4,
                strainer=abs(v[0])<.115 and abs(v[1])<.068 and abs(v[2]-.003)<.004 and r.tilt('sieve')<5,
                released=r.released('tray','lid','pan','sieve'),
                still=max(r.speed(n) for n in ['lid','tray','pan','sieve'])<.013,
                lid_x=p[0]*1000,lid_z=p[2]*1000,axis=A[0,2],tray_y=t[1]*1000)
