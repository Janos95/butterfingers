"""Source: https://huggingface.co/datasets/RDLwicked/gim_arm_industrial_assembly_teleop_3cam_joint (dataset) | 0.5–17.4 s | Licence: Apache-2.0

RDLwicked/gim_arm_industrial_assembly_teleop_3cam_joint
episode 0 at 0.5–17.4 s, Apache 2.0. Own path with the Franka.
Native 1280x720, 3 Hz. Top #1: extrusion 33–35 px, assume 30 mm.
Cap 105 px, pitch diameter 80 px, holes 13 px. Right wrist #8 and
left wrist #26 clearly show THREE alternating hex heads and three
open holes. Left #26 dark holes ~60 vs 390 px across the slanted rim.
Six centres (915,149),(903,105),(857,104),(825,148),(839,191),(883,192)
fit a 68 mm pitch circle at ~34 deg from horizontal, residual <1 px
for focal 710–1100. Rim at 600 mm camera depth for f=900, table at
~780. Fixture height estimated conservatively from stand and base.
Bore ~.49 of OD. Underside hidden: 10 x 15 studs on 11.6 holes,
42 x 10 pilot on 44 bore estimated. Rigid printed cap, fixed fixture.
"""
import numpy as np
from engine.compile import mat_quat
from engine.materials import loose

def yaw(deg):
    c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


seat=np.array([.117,.135,.141])
w=np.hypot(.5,.29)
K=np.array([[0,0,.29],[0,0,-.5],[-.29,.5,0]])
R=(np.eye(3)+np.sin(w)/w*K+(1-np.cos(w))/w**2*K@K)@yaw(4.)
start=np.array([0,0,.01505])
A=yaw(17.)
scene=dict(task='bolts_in_flange',exposure=.47,
           title='Seat the white cap with all three bolts through the black pipe flange and the rims flush. Move the gripper clear of the cap.',
           objects=[dict(name='cap',model='flange_cap',at=start.tolist(),quat=mat_quat(A).tolist(),**loose('plastic',.097)),
                    dict(name='flange',model='flange_receiver',at=seat.tolist(),quat=mat_quat(R).tolist()),
                    dict(name='bench',model='flange_table',at=[0,0,0])],
           views=[dict(eye=(.251,-.397,.43),target=(.07,.065,.082),fov=47),
                  dict(eye=(-.29,-.42,.33),target=(.055,.07,.096),fov=44)])


def success(r):
    U,p=r.frame('cap')
    Q=R.T@U
    c=R.T@(p-seat)
    a=np.arange(6)*np.pi/3
    holes=.034*np.stack([np.cos(a),np.sin(a)],1)
    fits=[]
    for z in [0,-.009]:
        for xy in holes[1::2]:
            u=c+Q@np.r_[xy,z]
            fits.append(np.linalg.norm(holes-u[:2],axis=1).min())
    rim_gap=c[2]+.045*np.linalg.norm(Q[2,:2])
    return dict(all_three=max(fits)<.00089,flush=-.0002<c[2] and rim_gap<.0011 and Q[2,2]>.999,
                still=r.speed('cap')<.01,released=r.distance('hand','cap')>.108,
                radial_mm=1000*max(fits),gap_mm=1000*rim_gap)
