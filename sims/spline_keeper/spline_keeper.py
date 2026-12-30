"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 120–175 s | Licence: CC BY 4.0

km6b_2 HomER v2 744, 120–175 s. toloka/homer-v2, CC BY 4.0.
At 120 s, plate about twice the thumb width, at 127.8 s about 1.5
times as long as wide. Estimated 42 x 26 x 2 mm. Use the finder's
17 mm six-spline reference, 2.2 mm groove and 30 mm bolt centres.
Tooth profile, pitch, recess and jaw pose estimated. Start just before
offering the plate to the shaft. Stationary motor and chain on stand,
simplified casing, pedal and loose bolts omitted. No tightening.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat

CENTER=np.array([0.,0.,.331])
START=CENTER+[.016,-.069,-.019]
ANGLE=-43.
a=np.radians(ANGLE)
Q=np.array([[np.cos(a),-np.sin(a),0],[0,0,-1],[np.sin(a),np.cos(a),0]])
scene=dict(title='Fit the little two-hole plate onto the shaft in front of the chain wheel. Leave it locked in the groove with both bolt holes lined up with the wheel holes and let go.',
           task='spline_keeper',holding=.0261,clearance=.1,exposure=.92,
           objects=[dict(name='keeper',model='keeper',at=START.tolist(),quat=mat_quat(Q).tolist(),**loose('metal',.009)),
                    dict(name='motor',model='countershaft',at=CENTER.tolist()),
                    dict(name='floor',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.12,-.34,.445),target=(0,0,.331),fov=37),dict(wrist=1)])


def success(r):
    R,t=r.frame('keeper')
    p=t-CENTER
    holes=p+np.outer([-.015,.015],R[:,0])
    projected=holes[:,[0,2]]
    return dict(in_groove=np.max(abs(holes[:,1]+.0011))<.00027,
                lined_up=np.linalg.norm(projected[[0,1]]-np.array([[-.015,0],[.015,0]])*np.sign(R[0,0]),axis=1).max()<.001,
                locked=abs(R[0,0])>.997 and -R[1,2]>.999,
                still=r.speed('keeper')<.015,released=np.linalg.norm(r.points('keeper','hand'),axis=1).min()>.035)
