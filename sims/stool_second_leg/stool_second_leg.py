"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Assemble_Stool (dataset) | 39–61 s | Licence: Apache-2.0

Unitree G1_Dex1_Assemble_Stool, ep. 0, 39–61 s, Apache 2.0.
At 39 s the second leg is in the right hand, the first and rail stand free.
Dimensions estimated against the desk grommet in both head views: 180 x 300
seat, 46 x 20 x 300 legs, 12 x 24 rail, 40 x 14 tenon. Sub-mm clearances,
tenon depth, and the held leg pose above the picture are estimates.
Own one-arm path: slide the loose rail through the first leg, seat the
second leg, then pinch the rail and slide it back to engage both mortises.
Idle and 25 mm offset fail. Passes with 16 ten-second pauses, no overflow.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat
from math import sin, cos, radians


def turn(a):
    c,s=cos(radians(a)),sin(radians(a))
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


start = [.336, -.124, .123]
angle = -14
leg = dict(model='stool_leg',**loose('wood',.175))
rail = dict(model='stool_rail',**loose('wood',.033))
scene = dict(title='Fit the leg in the gripper into the empty socket opposite the standing leg, with the crossbar fitted into both legs. Seat both legs fully and let go.',
             task='stool_second_leg',holding=.01996,clearance=.35,
             objects=[
                 dict(name='seat',model='stool_seat',at=[.46,0,.02405],**loose('wood',.81)),
                 dict(name='first',at=[.52,-.09,.02412],**leg),
                 dict(name='second',at=start,quat=mat_quat(turn(angle)@np.diag([-1.,-1.,1.])).tolist(),**leg),
                 dict(name='bar',at=[.46,-.09,.17412],**rail),
                 dict(name='spare',at=[.296,-.151,.0101],quat=mat_quat(np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])@turn(82.31)).tolist(),**leg),
                 dict(name='other',at=[.608,.156,.0101],quat=mat_quat(np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])@turn(-97.69)).tolist(),**leg),
                 dict(name='extra',at=[.257,0,.0121],yaw=90,**rail),
                 dict(name='table',model='cotter_bench',at=[0,0,0])],
             views=[dict(eye=(.10,-.66,.47),target=(.445,-.065,.15),fov=52),dict(wrist=True)])


def success(r):
    out={'upright':r.tilt('seat')<10}
    for name,x in [('first',.06),('second',-.06)]:
        R,t=r.frame(name)
        ends=r.local(np.array([t+R@[i,j,z] for i in (-.007,.007) for j in (-.02,.02) for z in (-.018,0)]),'seat')
        out[name+'_seated']=np.max(abs(ends[:,0]-x))<.008 and np.max(abs(ends[:,1]+.09))<.021 and np.max(abs(ends[1::2,2]))<.002
        # At z=150 mm the mortise runs from x=10.25 to 30.25 mm.
        # Each end must reach beyond the middle, including when the legs splay.
        pts=r.points('bar',name)
        end=pts[pts[:,0]>.0]
        out[name+'_joined']=len(end)>0 and .02025<end[:,0].mean() and abs(end[:,1].mean())<.001 and abs(end[:,2].mean()-.15)<.002
    return dict(**out,still=all(r.speed(n)<.03 for n in ('first','second','bar','seat')),released=np.linalg.norm(r.points('second','hand'),axis=1).min()>.04)
