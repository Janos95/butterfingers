"""Source: https://huggingface.co/datasets/Xense/pack_iphone_box_1119_taccap_rs00_subtask (dataset) | 43–77.8 s | Licence: Apache-2.0

tacv_5, Xense/pack_iphone_box_1119_taccap_rs00_subtask (Apache-2.0).
Episode 0, 43–77.8 s, rotated on table to work across the two ends.
Cover ~30 pixels across to ~26 for phone in head tile at 43 s. Assume
75 x 154 mm phone, 86 x 166 x 29 mm cover. Infer 1.5 mm board and
0.5 mm play per side. STAND-IN rigid paperboard, solid insert under
phone, omit trapped air. Weights and inset estimated. Own arm path.
"""
import numpy as np
from engine.materials import loose

scene=dict(title='Turn the white lid over and close the phone box with the phone inside. Seat all four corners fully, picture facing up, and let go with both hands.',
           task='phone_box_flip',hands=2,head=[0,-.54,.46],exposure=.78,clearance=.5,
           objects=[dict(name='cover',model='phone_cover',at=[0,.061,.0001],**loose('paper',.037)),
                    dict(name='tray',model='phone_tray',at=[0,-.061,0],**loose('paper',.043)),
                    dict(name='phone',model='handset',at=[0,-.061,.01605],**loose('metal',.19)),
                    dict(name='board',model=('table',dict(x0=-.42,x1=.42,y0=-.36,y1=.36)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.026,-.46,.41),target=(0,0,.072),fov=39),
                  dict(eye=(-.12,-.31,.116),target=(0,-.046,.038),fov=44)])


def success(r):
    R,p=r.frame('cover')
    B,q=r.frame('tray')
    corners=np.array([[i*.081,j*.041,.0274] for i in (-1,1) for j in (-1,1)])
    x,y,z=((corners@B.T+q-p)@R).T
    a,b,c=(r.frame('phone')[1]-q)@B
    return dict(closed=max(abs(x))<.0818 and max(abs(y))<.0418 and min(z)>.0011 and max(z)<.0025,
                upright=r.tilt('tray')<4 and r.tilt('cover')>176 and q[2]<.002,
                inside=abs(a)<.002 and abs(b)<.002 and abs(c-.016)<.001,
                still=all(r.speed(o)<.015 for o in ('cover','tray','phone')),
                free=all(np.linalg.norm(r.points('cover',h),axis=1).min()>.026 for h in ('hand','hand2')))
