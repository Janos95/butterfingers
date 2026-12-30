"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Assembling_Motor (dataset) | 5–47 s | Licence: Apache-2.0

Chain in four steps: bearing into the centre, spoked wheel over it, wired cover turned over, cover closed flush.
From: Unitree G1_Dex1_Assembling_Motor (Hugging Face, Apache-2.0), episode 200, 5-47 s.
Measured in the film (640 x 480): case 96 mm over all, 36 high; wheel 80 px beside it; bearing 11 px beside the 52 px case, and from
the jaws of the robot (1.04 of 4.49 rad of 86 mm): 20 mm; axle and hub of the wheel stand proud by 24 and 14 of 286 px.
STAND-IN: the seats inside, the plays (bearing 1.2 mm, wheel 1.5 mm in all, cover on the hub 1.0 mm in all, that is .5 mm each way), the masses and the
stiffness of the two wires are estimated; bearing and wheel stand on three points each; no screws in this episode either.
A cover that is not centred on the hub lies 1.5 mm proud of the rim; a wheel without the bearing under it stands .4 mm too low.
"""
import numpy as np
from engine.compile import mat_quat

LID = dict(at=[0, .0963, .0164], quat=[.99978, .0016, 0, .021])          # settled: inside up, rim against the case
scene = dict(
    task='G1_Dex1_Assembling_Motor_200', exposure=.7,
    title='Put the small bearing all the way into the hole in the centre of the motor, set the spoked wheel into the motor on top of it, then close the wired cover so that it lies flush on the rim all around.',
    objects=[dict(name='body',model='actuator_stator',at=[0,0,0],mass=.44,friction=.46),
             dict(name='bearing',model='actuator_bearing',at=[-.18,-.032,0],mass=.008,friction=.38),
             dict(name='wheel',model='actuator_rotor',at=[.186,-.085,.006],mass=.129,friction=.31),
             dict(name='lid',model='actuator_plate',**LID,mass=.074,friction=.37),
             dict(name='desk',model='motor_table',at=[0,0,0])],
    cables=[dict(name='wire'+str(i),radius=.00155,step=.003,density=.018,EI=.000002,friction=.5,
                 rgb=(.025,.021,.024) if i else (.86,.86,.84),
                 start=dict(to='body',at=[x,.046,.029],dir=[0,0,1]),
                 end=dict(to='lid',at=[x,.046,.003],dir=[0,0,-1]),
                 points=[[x,.0479,.031],[x,.050,.0291],[x,.0507,.0264],[x,.0509,.0237],[x,.0507,.0209],[x,.0505,.0181],[x,.0502,.0153]])
            for i,x in enumerate([-.002,.002])],
    views=[dict(eye=(.23,-.49,.555),target=(0,0,.05),fov=51),
           dict(eye=(-.32,-.42,.35),target=(0,0,.055),fov=57)])


def success(r):
    M, _ = r.frame('body')
    def fitted(n, height, radius, tol):
        A, p = r.frame(n)
        q = r.local(p,'body')
        return (np.linalg.norm(q[:2]) < tol and M[:,2] @ A[:,2] > .98 and
                abs(q[2]-height)+radius*np.linalg.norm((M.T@A[:,2])[:2]) < .001)
    return dict(bearing=fitted('bearing',.0242,.010,.00072), wheel=fitted('wheel',.01206,.0446,.00095),
                closed=fitted('lid',.036,.048,.0015), still=max(r.speed(n) for n in ('body','wheel','lid')) < .02)
