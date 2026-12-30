"""Source: https://hd-epic.github.io/ (dataset) | 64.86–73.3 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240204-120411, 64.86–73.3 s, CC BY-NC 4.0.
Own path from second approach. Estimated 45 mm blade, transparent safety
guard and snap profile. Four compliant lips use torsion springs at their roots.
"""
import numpy as np

scene=dict(title='Clip the clear guard over the swivelling blade of the peeler in your right hand. Let go of the guard so it stays on by itself.',
           hands=2,holding=.015,head=[0,-.48,.53],task='self_two_7',
           objects=[dict(name='peeler',model='swing_peeler',at=[.027,0,.228],mass=.058,friction=.7),
                    dict(name='guard',model='peel_shield',at=[-.046,-.016,.25],mass=.004,friction=.56),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.055,-.44,.48),target=(.03,0,.22),fov=47),
                  dict(eye=(.03,-.098,.393),target=(0,0,.228),fov=41)])


def success(r):
    a,p=r.frame('peeler/blade')
    b,q=r.frame('guard')
    gap=a.T@(q-p)
    checks={}
    for s in ('upper','lower'):
        for end in 'AB':
            name=s+end
            rot,t=r.frame('guard/'+name)
            point=a.T@(t+.00535*rot[:,0]+(-.00135 if s=='upper' else .00135)*rot[:,2]-p)
            checks[name]=point[0]>.0008 and abs(point[2])<.00498
    # 5.5 degrees: closed on all four lips the guard has 5.1 degrees of play and sags that far within ten seconds.
    return dict(**checks,aligned=abs(gap[0])<.00065 and abs(gap[1])<.0019 and abs(gap[2])<.00055
                and np.trace(a.T@b)>2.9907,raised=p[2]>.16,released=r.released('guard', hands=('hand2',)),
                dx=gap[0],dz=gap[2])
