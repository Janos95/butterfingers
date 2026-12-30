"""Source: https://assembly-101.github.io/ (dataset) | 437.4–445.1 s | Licence: CC BY-NC 4.0

Assembly101 CC BY-NC 4.0 non-commercial, Hugging Face
pablovela5620/assembly101-720p, nusar-2021_action_both_9032-c08a_9032_user_id_2021-02-25_154353
C10118 and C10115 437.4–445.1 s. Start in hand as at 439 s. Stop before
truck is turned to install the screw. From side frame at 444.6 s, boom
pin spacing ~2.5 tyre diameters, rearward slope ~9 degrees. Assume 48 mm
tyres, 10 mm bores, 7.8 mm screw shank, 0.6 mm cheek play, joint loads.
Extension fixed as screwed together in the film. Hook free to swing.
"""
import numpy as np
from engine.materials import loose,hinge
from scipy.spatial.transform import Rotation as R

pivot=np.array([.447,.015,.116])
first=pivot+[.048,-.061,.089]
def rot(a,b):
    return R.from_euler('ZY',[a,b],degrees=True)


view=dict(eye=(.22,-.36,.304),target=(.49,0,.119),fov=41)
wheels={'wheel'+i:hinge(.012,.024,friction=.00042,damping=.00019) for i in ('00','01','10','11')}
scene=dict(task='crane_boom',holding=.022,metric_contacts=True,
           title='Leave the green crane boom resting between the two white ears on the truck, with all three pivot holes lined up for the screw. The hook must hang clear beyond the back of the truck.',
           objects=[dict(name='boom',model='crane_jib',at=first.tolist(),quat=rot(-26,-18).as_quat().tolist(),
                         joints=dict(hook=hinge(.0028,.034,friction=.00002,damping=.000032)),**loose('plastic',.044)),
                    dict(name='truck',model='mobile_crane',at=[.447,.015,.00001],**loose('plastic',.234),
                         joints=dict(yoke=hinge(.014,.02,friction=.0011,damping=.00048),**wheels)),
                    dict(name='desk',model='cotter_bench',at=[0,0,0])],views=[view,dict(wrist=True)])


def success(r):
    A,p=r.frame('boom')
    eyes=r.local(p+np.array([-.011,.011])[:,None]*A[:,1],'truck/yoke')
    B,q=r.frame('boom/hook')
    tip=r.local(q-.033*B[:,2],'truck')
    return dict(aligned=np.linalg.norm(eyes[:,[0,2]],axis=1).max()<.0011 and abs(eyes[:,1].mean())<.00075,
                hook=tip[0]>.094 and B[2,2]>.92,
                stable=max(r.speed(x) for x in ['boom','truck','boom/hook'])<.015,
                released=np.linalg.norm(r.points('boom','hand'),axis=1).min()>.034)
