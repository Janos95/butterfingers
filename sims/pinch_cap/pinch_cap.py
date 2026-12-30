"""Source: https://holoassist.github.io/ (dataset) | 61.3–71.1 s | Licence: CDLA-Permissive-2.0

HoloAssist z023-june-21-22-dslr 61.3–71.1 s, CDLA-Permissive-2.0.
Own path. Scale from an estimated 58 mm lens. Recess represents the filter
thread at the latch depth. Approximate spring travel, no loose camera strap.
"""
import numpy as np

scene=dict(title='Put the black cap on the lens of the camera in your right hand. Release the cap with both catches engaged.',
           hands=2,holding=.064,head=[0,-.48,.53],task='self_two_6',
           objects=[dict(name='camera',model='slr_front',at=[.036,0,.276],mass=.64,friction=.69),
                    dict(name='cap',model='pinch_cover',at=[-.046,.018,.329],mass=.014,friction=.57),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.05,-.49,.57),target=(0,0,.26),fov=47),
                  dict(eye=(-.07,-.165,.492),target=(0,0,.276),fov=45)])


def success(r):
    a,p=r.frame('camera')
    b,q=r.frame('cap')
    gap=a.T@(q-p)
    checks={}
    for s,name in [(-1,'near'),(1,'far')]:
        rot,t=r.frame('cap/'+name)
        point=a.T@(t+s*.0297*rot[:,1]-.0032*rot[:,2]-p)
        checks[name+'_caught']=.0291<np.linalg.norm(point[:2])<.0306 and -.0042<point[2]<-.002
    return dict(**checks,flush=np.linalg.norm(gap[:2])<.0011 and abs(gap[2])<.0008 and a[:,2]@b[:,2]>.999,
                released=r.released('cap', hands=('hand2',)), raised=p[2]>.18, height=gap[2])
