"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 355–425 s | Licence: CC BY 4.0

km6b_3. HomER v2 729, toloka/homer-v2 CC BY 4.0, 355–425 s.
The person seats the cover backwards around 378 s and takes it off
again. Start held just after lifting for the correction. The other
hand steadies the heavy base, loose here. No fastening screws yet.

At 378 s the top is about 149 x 100 px in a 450 px tile, and the dark
strap about 14 px wide. Assume 220 x 145 mm and 20 mm strap. The round
hole and open slot are near opposite ends. Estimate 0.8 mm of play at
each edge and 1 mm sheet. Handle kept arched and rigid. Vents simplified,
cord and small tools omitted. Estimated masses, poses and motion.
"""
import numpy as np
from engine.materials import loose

START=[.065,-.032,.152]
YAW=152.
scene=dict(title='Seat the red cover level on the regulator with both sides outside the base and the slotted end at the white meter panel. Leave both top screw openings lined up and let go.',
           task='regulator_hood',holding=.0201,exposure=.81,clearance=.8,
           objects=[dict(name='cover',model='regulator_cover',at=START,yaw=YAW,**loose('lacquer',.57)),
                    dict(name='base',model='regulator_base',at=[0,0,.0001],**loose('metal',4.2,glide=.7)),
                    dict(name='bench',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.294,-.28,.642),target=(.024,0,.139),fov=48),dict(wrist=1)])


def success(r):
    R,t=r.frame('cover')
    B,p=r.frame('base')
    corners=np.array([[x,y,0] for x in [-.110,.110] for y in [-.0715,.0715]])
    delta=(corners@R.T+t-p)@B-corners
    holes=np.array([[-.103,0,.109],[.107,0,.109]])
    err=(holes@R.T+t-p)@B-holes
    return dict(sides_outside=np.max(abs(delta[:,:2]))<.0011,
                level=np.max(abs(delta[:,2]))<.0009,
                screws_aligned=np.linalg.norm(err[:,:2],axis=1).max()<.0011,
                upright=r.tilt('base')<5,still=r.speed('cover')<.015,
                released=np.linalg.norm(r.points('cover','hand'),axis=1).min()>.034)
