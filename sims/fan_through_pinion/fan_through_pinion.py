"""Source: https://huggingface.co/datasets/KratosWen/IMPACT (dataset) | 8.8–18.2 s | Licence: CC BY-NC-SA 4.0

IMPACT v1.1, KratosWen/IMPACT, KIT, AL07EJ17_Reassembly_A_002,
top and ego 8.8–18.2 s, CC BY-NC-SA 4.0. same licence.
Start at the two-handed alignment. Estimated 72 mm case, 18 mm
pinion and 8 mm spindle. Bore play, friction, masses and depth inside
the casting guessed. Fixed case, simplified teeth, smooth threaded end.
"""
import numpy as np

scene = dict(task='ro6b_2', hands=2, exposure=1.4, holding=.018, head=[0,-.5,.6],
    title='Fit the small black gear onto the shaft inside the housing, teeth facing away from the white fan. Seat the gear against the shaft shoulder and the fan against the housing, then let go with both hands.',
    objects=[dict(name='housing',model='cast_gear_case',at=[0,0,0]),
             dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0]),
             dict(name='gear',model='bevel_gear',mass=.014,friction=.36,at=[0,0,.084]),
             dict(name='shaft',model='fan_armature',mass=.23,friction=.27,at=[.020,0,.036])],
    views=[dict(eye=(-.175,-.374,.172),target=(.057,0,.076),fov=42),
           dict(eye=(-.184,-.286,.26),target=(.025,0,.042),fov=39)])


def success(r):
    A,a=r.frame('shaft')
    B,b=r.frame('gear')
    d=A.T@(b-a)
    return dict(fan=abs(a[0]) < .0008 and np.linalg.norm(a[1:]-[0,.036]) < .0005,
                shoulder=abs(d[0]) < .0008, through=np.linalg.norm(d[1:]) < .00023,
                teeth=A[:,0]@B[:,0] > .9994,
                released=all(np.linalg.norm(r.frame(h)[1]-p)>.048
                             for h in ('hand','hand2') for p in (b, a, a+A[:,0]*.065,
                                                                   a+A[:,0]*.11, a+A[:,0]*.15)))
