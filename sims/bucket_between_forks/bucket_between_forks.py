"""Source: https://assembly-101.github.io/ (dataset) | 245.3–248.1 s | Licence: CC BY-NC 4.0

Assembly101 CC BY-NC 4.0, non-commercial, 9012-c14b 2021-02-01 164944.
C10115 and C10118 245.3–248.1 s; tried again before bolt at 250–255.
Scale against adult fingers and wheel, overhead bucket ~58 px, wheel
~40 px. Assume 68 mm scoop, 46 mm tires, 7.6 mm lug in 8.5 mm fork,
6 mm bolt through 6.7 mm holes. End just before fastening.
STAND-IN: screw friction holds the arm in place of the helper's fingers.
The hinge can slip under load and the vehicle is loose. Elbow rigid.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='bucket_between_forks',title='Hold the tab under the yellow bucket between the black fork tips so a bolt can pass through all three holes. Leave the bolt out.',
           holding=.0681,exposure=.91,floor=-.74,objects=[
           dict(name='scoop',model='backhoe_scoop',at=[-.104,-.104,.174],yaw=28,**loose('plastic',.029)),
           dict(name='digger',model='backhoe',at=[0,0,.0001],joints=dict(boom=dict(mass=.018,friction=.026,damping=.0005,mu=.35)),**loose('plastic',.164)),
           dict(name='cab',model='backhoe_cab',at=[-.151,.042,.0001],yaw=16,**loose('plastic',.042)),
           dict(name='pin',model='digger_pin',at=[-.085,-.015,.00535],**loose('plastic',.004)),
           *[dict(name='spare'+str(i),model='digger_pin',at=[.104+i*.025,-.063,.00535],yaw=69+i*18,**loose('plastic',.004)) for i in range(2)],
           *[dict(name='wheel'+str(i),model='backhoe_tire',at=[-.22+i*.051,-.165,.0001],**loose('plastic',.012)) for i in range(4)],
           dict(name='desk',model=('breaker_bench',dict(mat=False)),at=[0,0,0]),
           dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-.741])],
           views=[dict(eye=(.31,-.46,.32),target=(-.04,-.03,.105),fov=45),dict(eye=(-.41,-.24,.32),target=(-.03,-.04,.12),fov=46)])


def success(r):
    m,p=r.frame('scoop')
    # Measure both ends of the lug bore along the common axis of the fork bores.
    a,b=r.frame('digger/boom')
    q=(p+np.array([[-.0038],[.0038]])*m[:,0]-b)@a-[0,-.064,.087]
    off=np.linalg.norm(q[:,1:],axis=1).max()
    return dict(between=abs(q[:,0]).max()<.0043 and abs(m[:,0]@a[:,0])>.998,
                aligned=off<.00035,held=np.linalg.norm(r.points('scoop','hand'),axis=1).min()<.04,
                still=r.speed('scoop')<.01 and r.speed('digger/boom')<.01,
                bolt_out=np.linalg.norm(r.frame('pin')[1]-p)>.03,error_mm=off*1000)
