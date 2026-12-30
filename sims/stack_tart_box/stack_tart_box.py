"""Source: https://hd-epic.github.io/ (dataset) | 446.3–452.52 s | Licence: CC BY-NC 4.0

HD-EPIC P02-20240211-141313, 446.3–452.52 s, CC BY-NC 4.0.
Native 1408, 445.875 s: 320 by 233 px tilted lid, 210 x 35 px long
flap, 8 px gasket, fingers about 28 px. Assume 18 mm finger and
204 x 154 mm lid. Hidden lip estimated from gasket, 3 mm hook overlap,
1.2 mm play at guide skirt. Clipped when return bars sit below rim.
Hinge detents stand in for local flex. Filled box is a single rigid
load, lower one fixed. Nearby counter replaces walk between worktops.
"""
import numpy as np
from engine.materials import loose,hinge,catch

clips=('east','west','near','far')
scene=dict(task='stack_tart_box',hands=2,head=[0,-.6,.7],exposure=.5,
           title='Fasten all four lid flaps on the front box and leave it stacked squarely on the matching blue-rimmed box behind it. Let go with both hands.',
           objects=[dict(name='box',model='tart_tray',at=[0,0,.00002],**loose('plastic',.34)),
                    dict(name='lid',model='tart_lid',at=[0,0,.06005],**loose('plastic',.105),
                         joints={k:dict(**hinge(.006 if i<2 else .011,.024,friction=.003,damping=.00035),
                                        **catch(2.,.024,at=np.pi/2,near=.072)) for i,k in enumerate(clips)}),
                    dict(name='counter',model='tart_counter',at=[0,0,0])],
           views=[dict(eye=(.06,-.59,.56),target=(0,.117,.056),fov=48)])


def success(r):
    R,p=r.frame('box')
    L,q=r.frame('lid')
    angles=np.array([r.angle('lid/'+k) for k in clips])
    edge=np.array([[x,y,0.] for x in [-.094,.094] for y in [-.069,.069]])
    error=np.linalg.norm(q-p-R[:,2]*.06+edge@(L-R).T,axis=1).max()
    footprint=np.abs(p-[0,.265,.065]+edge@(R-np.eye(3)).T).max(axis=0)
    return dict(clipped=angles.min()>90-np.degrees(.072),registered=error<.0028,
                stacked=max(footprint[:2])<.004 and footprint[2]<.0015 and R[2,2]>.999,
                still=max(r.speed('box'),r.speed('lid'))<.01,
                released=r.released('box', 'lid'),
                worst_deg=angles.min(),gap_mm=1000*error,miss_mm=max(footprint[:2])*1000)
