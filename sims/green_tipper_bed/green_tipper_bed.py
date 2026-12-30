"""Source: https://assembly-101.github.io/ (dataset) | 207.4–216 s | Licence: CC BY-NC 4.0

Assembly101 via pablovela5620/assembly101-720p,
9014-a12, C10118 207.4–216 s. CC BY-NC 4.0 non-commercial.
About 78 px across the bed against 180 px bumper to nose on a 305 px crop.
Chassis eyes ~76 px apart, green pair ~90 px on the 410 px rear crop,
bores ~14 px. Estimate 84 mm bed width, 8 mm bores, 4 mm webs,
1.1 mm axial clearance, dimensions of the concealed ribs inferred.
One hand steadies the truck in the film. Here it is loose. Wheels and
fasteners lying apart from the work area omitted. Franka path ours.
"""
import numpy as np
from engine.materials import loose

scene=dict(title='The green dump bed should rest upright on the orange truck with its open end at the rear. Align both pairs of round hinge holes for the pins and leave the bed unsupported by the gripper.',
    task='green_tipper_bed',holding=.00408,exposure=.53,
    objects=[dict(name='bed',model='tip_bed',at=[-.119,-.12,.131],yaw=-27,**loose('plastic',.069)),
             dict(name='truck',model='tipper_truck',at=[.029,0,.00002],**loose('plastic',.192)),
             dict(name='bench',model='toy_table',at=[0,0,0])],
    views=[dict(eye=(.32,-.445,.303),target=(-.03,-.045,.068),fov=42),dict(wrist=1)])


def success(r):
    R,t=r.frame('bed')
    a,b,c=r.local(t+np.array([[-.0251,0,0],[.0251,0,0],[0,.057,-.009]])@R.T,'truck')
    return dict(holes_aligned=all(np.linalg.norm(p[1:]-[-.035,.033])<.0014 for p in (a,b)),
                nested=abs(a[0]+.0251)<.0015 and abs(b[0]-.0251)<.0015,
                seated=abs(c[2]-.024)<.0015 and c[1]>0 and r.tilt('bed')<4,
                still=max(r.speed(n) for n in ('bed','truck'))<.01,
                clear=np.linalg.norm(r.frame('hand')[1]-t)>.12)
