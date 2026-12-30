"""Source: https://huggingface.co/datasets/KratosWen/IMPACT (dataset) | 83.5–91 s | Licence: CC BY-NC-SA 4.0

KIT IMPACT v1.1 AL07EJ17_Reassembly_A_002, 83.5–91s.
KratosWen/IMPACT, CC BY-NC-SA 4.0. Top frame 83.8s: bearing plate
~40 px in 76 px bin. Assume 66 mm plate and 116 mm bin pitch. At 87s
ego view spindle ~42 px vs 190 px hub. Estimate M14, 52 mm land,
.22 radial play. Tooth counts and flanks unseen: opposed tapered teeth
on independently turning shafts approximate the bevel pair. Housing
rest replaces supporting hand. Bearing drag, mass and depth inferred.
"""
import numpy as np

scene=dict(task='grinder_bearing_plate',exposure=.65,clearance=.22,
           title='Seat the black spindle plate flat on the open gearbox with all four screw holes lined up. Let go.',
           objects=[dict(name='plate',model='gear_carrier',mass=.115,friction=.4,at=[-.102,.321,.0231],yaw=9,
                         joints=dict(spindle=dict(mass=.16,friction=.008,damping=.001))),
                    dict(name='gearbox',model='gear_housing',at=[0,0,.052],
                         joints=dict(pinion=dict(mass=.13,friction=.009,damping=.002))),
                    dict(name='desk',model='bins',at=[0,0,0])],
           views=[dict(eye=(.39,-.48,.58),target=(-.04,.157,.05),fov=46),
                  dict(eye=(-.39,-.41,.45),target=(-.04,.157,.05),fov=50)])


def success(r):
    R,p=r.frame('plate')
    holes=np.array([[x,y,0.] for x in [-.025,.025] for y in [-.025,.025]])
    q=r.local(holes@R.T+p,'gearbox')
    err=np.linalg.norm(q[:,None,:2]-holes[None,:,:2],axis=-1).min(1)
    return dict(seated=np.max(abs(q[:,2]))<.00045 and R[2,2]>.99,
                aligned=max(err)<.0012,still=r.speed('plate')<.02,
                released=np.linalg.norm(r.points('plate/spindle','hand'),axis=1).min()>.03)
