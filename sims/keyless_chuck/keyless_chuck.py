"""Source: https://huggingface.co/datasets/FraunhoferIPK/IndEgo/resolve/main/Mistake_Detection/Task_7/mp4_480/07_u01_r02_c_01_480.mp4 | 7–50 s | Licence: CC BY 4.0

IndEgo Mistake_Detection, Task 7, 07_u01_r02_c_01_480, CC BY 4.0.
7–50 s from the battery already off. At 43 s the pack spans ~66 px and
the sleeve ~46 px. Assume 58 mm pack and 44 mm sleeve. Steel shanks
estimated at 8 and 5 mm. Bench cradle replaces supporting hand, two
smooth rigid shafts replace flutes. Shortened geared travel (0.7 mm/rad),
rail section and spring force inferred. The parts tray catches the old bit.
"""
import numpy as np
from engine.materials import loose

jaws={f'tooth{i}':dict(mass=.012,friction=.18,damping=.65,mu=.4,
                      gear=dict(source='drill/sleeve',ratio=-.0007)) for i in range(3)}
scene=dict(task='keyless_chuck',exposure=.47,physics=dict(iterations=12,relax=5),
    title=('Change the drill bit. The thin gold bit must be seated all the way in and clamped tight, straight and centered between all three jaws. '
           'Leave the thick bit lying on the bench or in the yellow tray, the battery slid fully home on both rails with the red latch engaged, and let go.'),
    objects=[dict(name='drill',model='keyless_drill',at=[0,0,0],
                  joints=dict(sleeve=dict(mass=.074,friction=.045,damping=.003,mu=.65),
                              dog=dict(mass=.009,friction=.1,damping=1,mu=.25,stiffness=540,rest=-.0006),**jaws)),
             dict(name='old',model='keyless_old',at=[0,0,.09],**loose('metal',.031)),
             dict(name='new',model='keyless_new',at=[-.143,.079,.005],**loose('metal',.010)),
             dict(name='pack',model='keyless_pack',at=[.145,.126,0],**loose('plastic',.19)),
             dict(name='stand',model='keyless_rack',at=[-.143,.079,0]),
             dict(name='bench',model='keyless_bench',at=[0,0,0])],
    views=[dict(eye=(.65,.30,.62),target=(-.014,0,.079),fov=42),
           dict(eye=(-.5,.32,.39),target=(0,0,.094),fov=51)])


def success(r):
    A,p=r.frame('new')
    line=1000*(p+np.array([[0],[.042]])*A[:,2])
    # Contact on every flat, accounting for the shank's actual 48-sided section.
    theta=np.arange(48)*np.pi/24
    rim=np.column_stack([2.5*np.cos(theta),2.5*np.sin(theta),np.zeros(48)])
    shank=np.vstack([rim+[0,0,z] for z in (.2,40.8)])@A.T+p*1000
    jaw_angles=np.arange(3)*2*np.pi/3
    normals=np.column_stack([np.cos(jaw_angles),np.sin(jaw_angles)])
    penetration=(shank[:,:2]@normals.T).max(axis=0)-np.array([4+1000*r.angle('drill/'+n) for n in jaws])
    B,q=r.frame('pack')
    ends=1000*(q+np.array([[0],[.085]])*B[:,2])
    C,t=r.frame('old')
    oldends=1000*(t+np.array([[0],[.098]])*C[:,2])
    return dict(centered=np.linalg.norm(line[:,:2],axis=1).max()<.45 and r.tilt('new')<1.5,
                seated=abs(line[0,2]-90)<1.8,
                tight=penetration.min()>0,
                locked=abs(ends[:,:2]-[160,0]).max()<1.8 and abs(ends[0,2]-6)<1.3
                       and B[0,0]>.997 and r.angle('drill/dog')<.0005,
                removed=oldends[:,2].max()<14 and abs(C[2,2])<.09 and
                        abs(oldends[:,:2]).max(axis=0)[0]<630 and abs(oldends[:,1]).max()<410,
                still=max(r.speed(n) for n in ('new','old','pack'))<.02,
                clear=r.released('old','new','pack','drill',hands=('hand',),clearance=.01))
