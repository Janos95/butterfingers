"""Source: https://hd-epic.github.io/ (dataset) | 1572.8–1577.4 s | Licence: CC BY-NC 4.0

HD-EPIC P08-20240620-180825, 1572.8–1577.4 s. CC BY-NC 4.0.
Own path. The two blades are separate rigid bodies, no hinge or latch.
Estimate 21 cm shears from the hands. Key dimensions estimated from the brief.
"""
import numpy as np

scene=dict(title='Join the two halves of the kitchen shears at the pin and close the blades so they stay locked together.',
           hands=2,holding=.012,head=[0,-.5,.56],task='km6b_6',
           objects=[dict(name='pin',model='split_shears',at=[-.025,0,.21],yaw=-45,mass=.064,friction=.58),
                    dict(name='slot',model=('split_shears',dict(upper=True)),at=[.03,.01,.246],yaw=45,mass=.061,friction=.58),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.04,-.48,.78),target=(0,0,.21),fov=48),
                  dict(eye=(.015,-.09,.52),target=(0,0,.21),fov=49)])


def success(r):
    a,p = r.frame('pin')
    b,q = r.frame('slot')
    gap = a.T @ (q-p)
    return dict(engaged=abs(gap[0])<.0004 and abs(gap[1])<.0019 and .0018<gap[2]<.0028,
                closed=np.trace(a.T@b)>2.987, level=a[:,2]@b[:,2]>.9998,
                pin_depth=gap[2], lateral=gap[0])
