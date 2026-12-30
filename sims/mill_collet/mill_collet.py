"""Source: https://archive.org/details/VerticalMill_Details9and10_Length | 572–590 s | Licence: CC BY-NC 3.0 US

Blue Ridge Community College, Vertical Milling of the
Clamp Details 9 and 10 - Length, 555-572, 572-590 s, CC BY-NC 3.0 US.
R8 31.75/24.10 x 102.3 and 3.7 land from trumil.com/r8-collet.html,
Bridgeport brochure 16 deg 51 min included angle, Machinery's Handbook
5/32 x 3/32 keyway. Unloaded split collet modelled rigidly. Inferred
3.5 pin, .17 radial guide play, .15 pitch-radius thread clearance, two
turns to finger tight. 7/16-20 UNF represented by truncated 60 deg
flanks. Upper head height, bar, grip and vise placement estimated.
Start in hand as the top enters the nose. No end mill or wrench.
"""
import numpy as np

D=.0111125
P=.00127
Q=[1.,0.,0.,0.]
scene=dict(task='mill_collet',hands=2,holding=.03175,head=[0,-.67,.39],
           title='Seat the split collet held by the left gripper fully in the spindle with its slot over the pin. Screw in the hex drawbar on top until it holds the collet up and let go with both hands.',
           exposure=1.1,metric_contacts=True,floor=-.301,
           objects=[
               dict(name='collet',model='collet',mass=.246,friction=.39,roll=1e-9,
                    at=[0,0,.003],quat=[.99144486,.13052619,0,0],thread_mu=.14),
               dict(name='bar',model='mill_bar',mass=.403,friction=.34,roll=1e-9,
                    at=[0,0,.11229],quat=Q,thread_mu=.14),
               dict(name='mill',model='mill_quill',at=[0,0,0])],
           views=[dict(eye=(.83,-1.01,.31),target=(0,0,.192),fov=43),dict(eye=(.16,-.31,-.068),target=(0,0,-.029),fov=36)])


def success(r):
    R,p=r.frame('collet')
    S,q=r.frame('bar')
    turn=np.unwrap([np.arctan2(A[1,0],A[0,0]) for A,_ in
                    (r.frame('bar',i) for i in range(len(r.states)))])
    overlap=p[2]-q[2]+.01651
    return dict(seated=abs(p[2]-.0986)<.0007 and np.linalg.norm(p[:2])<.0004 and R[2,2]<-.999,
                keyed=R[1,1]<-.998,threaded=overlap>.00195 and turn[0]-turn[-1]>2*np.pi,
                supported=abs(q[2]-.11227)<.0004 and max(r.speed('bar'),r.speed('collet'))<.012,
                released=all(np.linalg.norm(r.points(b,h),axis=1).min()>.035
                             for b in ('collet','bar') for h in ('hand','hand2')),
                turns=(turn[0]-turn[-1])/(2*np.pi),engaged_mm=overlap*1000)
