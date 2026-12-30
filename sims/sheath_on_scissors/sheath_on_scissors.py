"""Source: https://hd-epic.github.io/ (dataset) | 1943.9–1945.7 s | Licence: CC BY-NC 4.0

HD-EPIC P03-20240216-185832, 1943.9–1945.7 s, CC BY-NC 4.0, non-commercial.
At 1408 x 1408 around 1945 s the slotted sleeve is about 163 x 39 px,
the pivot about 19 px across. At 1944.5 s the blades from tip to pivot
span about 146 px. Estimated from 11 mm pivot: 95 x 24 mm cover for
100 mm blades. Thickness and clearance estimated, no evidence of a latch.
The person holds the shears still in the other hand. Here both are loose.
"""
import numpy as np
from engine.materials import loose, hinge

scene=dict(task='P03-20240216-185832',exposure=.65,
    title='Fit the red safety cover over both closed blades of the kitchen scissors, all the way to the pivot.',
    objects=[dict(name='scissors', model='kitchen_shears', at=[-.086,-.045,.0057], yaw=8,
                  joints=dict(upper=hinge(.054,.1)), **loose('plastic',.054)),
             dict(name='cover', model='slotted_sheath', at=[.103,.02,.0047], yaw=-22, **loose('plastic',.011)),
             dict(name='counter', model='kitchen_prep_area', at=[0,0,0])],
    views=[dict(eye=(.19,-.38,.471),target=(0,0,.008),fov=58),
           dict(eye=(-.18,-.418,.32),target=(-.01,-.01,.012),fov=58)])


def success(r):
    M,p=r.frame('cover')
    # Both tips and the wide heels must lie inside the throat, measured
    # relative to the moving sleeve. The mouth should stop by the screw.
    def safe(name,sign):
        A,q=r.frame(name)
        end,heel=r.local(q+np.array([[.1,0,.001*sign],[.012,.007*sign,.001*sign]])@A.T,'cover')
        return (.088<end[0]<.0933 and abs(end[1])<.0016 and abs(end[2])<.0017 and
                0<heel[0]<.006 and abs(heel[1])<.0094 and abs(heel[2])<.0017)
    return dict(lower=safe('scissors',-1), upper=safe('scissors/upper',1),
                closed=abs(r.angle('scissors/upper'))<1.8,
                still=max(r.speed('scissors'),r.speed('cover'))<.01)
