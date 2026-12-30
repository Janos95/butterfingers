"""Source: https://holoassist.github.io/ (dataset) | 23–51 s | Licence: CDLA-Permissive-2.0

HoloAssist z115-aug-04-22-marius_assemble 23–51 s, CDLA-Permissive-2.0.
First fastening of two crossed Marius frames. 19 mm tubing, flattened width
25 mm and 10 mm flats estimated as in stool_nut_tight against 320 mm seat.
Assume M6 x 30, hole 6.9, play .15 mm. Model flattened tube as solid.
Start after picking up hardware. Stop after starting the nut, before tightening.
"""
import numpy as np
from engine.threads import facing
from engine.materials import loose
from engine.compile import mat_quat

def flip(a):
    c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
    return mat_quat(np.array([[c,s,0],[s,-c,0],[0,0,-1.]])).tolist()

scene=dict(task='z115-aug-04-22-marius_assemble',floor=-.75,hands=2,holding=.01006,head=[0,-.52,.56],exposure=.65,metric_contacts=True,
    title='Fit the bolt down through both crossed white stool frames and thread the nut onto it from below. Leave the nut hanging on the threads with both hands clear.',
    objects=[
        dict(name='lower',model='cross',at=[0,0,.0001],yaw=45,**loose('metal',.73)),
        dict(name='upper',model=('cross',dict(upper=True)),at=[0,0,.0001],yaw=-45,**loose('metal',.73)),
        dict(name='bolt',model='cross_bolt',at=[.036,-.024,.475],quat=flip(-30),mass=.009,friction=.28,thread_mu=.16),
        dict(name='nut',model=('metric_nut',dict(d=.006,pitch=.001,height=.005,flats=.010,play=.00015)),at=[-.042,-.020,.336],quat=flip(-90),mass=.0025,friction=.2,roll=1e-9),
        dict(name='desk',model='cross_desk',at=[0,0,0])],
    views=[dict(eye=(.18,-.51,.517),target=(0,0,.39),fov=43),dict(wrist=1),dict(wrist=2)])

def success(r):
    B,p=r.frame('bolt')
    R,n=facing(*r.frame('nut'),B[:,2],.005)
    x,y,z=B.T@(n-p)
    return dict(through=all(np.linalg.norm(r.local(p,k)[:2])<.001 for k in ('lower','upper')) and .416<p[2]<.420,
                retained=bool(np.hypot(x,y)<.0003 and .018<z<.029 and B[:,2]@R[:,2]>.999),
                clear=all(np.linalg.norm(r.points(part,hand),axis=1).min()>.03
                          for hand in ('hand','hand2') for part in ('bolt','nut')),
                still=r.speed('nut')<.005)
