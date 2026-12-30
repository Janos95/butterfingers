"""Source: https://bark.video/videos/watch/96efb41a-9c0e-4016-8438-7e7bec59b5e3 | 650.5–656.8 s | Licence: CC BY-NC-SA 4.0

PeerTube 96efb41a-9c0e-4016-8438-7e7bec59b5e3, 650.5–656.8 s.
CC BY-NC-SA 4.0. Right hand holds the cylinder at the start.
Green padlock assumed 40 x 19, plug 10 mm across by 26 long against the mat grid.
STAND-IN: support in place of the left hand, fixed shackle, whole cylinder
with driver fixed in key-out orientation. Estimated clearance .20 mm per
side, unseen 2.5 mm cross driver, .23 mm play into a freely turning cam.
"""
import numpy as np
from engine.materials import loose


scene=dict(task='cylinder_in_padlock',title='Push the silver lock cylinder into the green padlock until its face sits flush. Let go.',
           holding=.0181, floor=-.74,exposure=.96,
           objects=[dict(name='plug',model='lock_plug',at=[.042,-.108,.052],yaw=21,**loose('metal',.024)),
                    dict(name='lock',model='padlock',at=[0,0,.031],joints=dict(cam=dict(mass=.004,mu=.3,friction=.002,damping=.0001))),
                    dict(name='mat',model='breaker_bench',at=[0,0,0]),
                    dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-.741])],
           views=[dict(eye=(.21,-.26,.21),target=(0,-.03,.04),fov=41),
                  dict(eye=(-.16,-.25,.14),target=(0,-.02,.032),fov=39)])


def success(r):
    m,p=r.frame('plug')
    c,o=r.frame('lock/cam')
    # The four ends of the driver must actually be in the socket.
    ends=np.array([[.0037,.0285,0],[-.0037,.0285,0],[0,.0285,.0026],[0,.0285,-.0026]])
    tips=(ends@m.T+p-o)@c
    return dict(flush=abs(p[1])<.00065 and np.linalg.norm(p[[0,2]]-[0,.031])<.00045,
                engaged=tips[:,1].min()>.0277 and abs(tips[:2,2]).max()<.0005 and abs(tips[2:,0]).max()<.0005,
                released=np.linalg.norm(r.points('plug','hand'),axis=1).min()>.028,
                still=r.speed('plug')<.01, proud_mm=-1000*p[1])
