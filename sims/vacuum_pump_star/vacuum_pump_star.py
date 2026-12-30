"""Source: https://diode.zone/videos/watch/fb521215-007c-4093-ba0d-a196a92605c6 | 848–892 s | Licence: CC BY-SA

uglyhack, Vacuum sealer test & teardown, diode.zone
fb521215-007c-4093-ba0d-a196a92605c6, 848–892 s, CC BY-SA.
1280x720, 3 Hz from 848. #39 head ~134 px, #72 star lobes ~30 px
on a 145 px shell, #87 disc ~47 px with 6–7 px bore on 138 px
shell, #91 pin 4–5 px on ~140 px shell. Assume OD 30 mm, pin
1.02 mm, bore 1.40 mm. Hidden depths, backlash and masses estimated.
Assemble inverted on a bench fixture for one arm. No tube or wires.
Rigid stems with running clearance stand in for rubber. No pumping.
"""
import numpy as np
from engine.materials import loose,hinge

parts=[('cap','manifold',-104,-55,10,0,.006),
       ('block','valve_block',-87,78,0,18,.009),
       ('star','pump_star',44,-74,0,-24,.0018),
       ('motor','vacuum_motor',115,-68,15.7,0,.088)]
scene=dict(task='vacuum_pump_star',exposure=.48,
           title='Reassemble the vacuum pump on the middle stand with the cap underneath. Seat the valve block on the cap, the white star on all three black stems and its steel pin in the turning disc, with the motor rim flush against the block. Let go.',
           objects=[dict(name=n,model=m,at=[x*.001,y*.001,(z+.02)*.001],**(dict(quat=[-.70710678,0,0,.70710678]) if n=="motor" else dict(yaw=a)),
                         **loose('plastic',w),**(dict(joints=dict(eccentric=hinge(.002,.005,friction=.00028,damping=.00001))) if n=='motor' else {}))
                    for n,m,x,y,z,a,w in parts]+[dict(name='bench',model='vacuum_jig',at=[0,0,0])],
           views=[dict(eye=(.12,-.355,.321),target=(0,.003,.021),fov=40)])


def success(r):
    def frame(n):
        A,p=r.frame(n)
        return A,p*1000
    def circle(n,radius,z):
        A,p=frame(n)
        return np.array([[0,radius,z],[-.8660254*radius,-.5*radius,z],[.8660254*radius,-.5*radius,z]])@A.T+p
    def err(a,b):
        return np.linalg.norm(a[:,None]-b[None],axis=2).min(1).max()
    A,p=frame('cap')
    S,s=frame('star')
    D,d=frame('motor/eccentric')
    cam=max(np.linalg.norm(s+S[:,2]*(z-.48)-(d+D@[-2.45,0,z])) for z in [8.55,12.4])
    cap=err(circle('cap',-11.85,7),circle('block',-11.85,0))
    stems=err(circle('star',6.4,0),circle('block',6.4,9.98))
    rim=err(circle('motor',-11.85,0),circle('block',-11.85,9.5))
    away=min(np.linalg.norm(r.points(n)-r.frame('hand')[1],axis=1).min() for n,*_ in parts)      # or the open jaws clear of everything
    return dict(stand=np.linalg.norm(p-[10,32,50])<.55 and A[2,2]>.999,
                manifold=cap<.44,three=stems<.39,pin=cam<.30,closed=rim<.43,
                released=away>.035 or r.released(*(n for n,*_ in parts),hands=('hand',),clearance=.002),still=max(np.linalg.norm(np.ptp(r.track(n)[-50:],axis=0)) for n,*_ in parts)<.0002,
                cap_mm=cap,stem_mm=stems,pin_mm=cam,rim_mm=rim)
