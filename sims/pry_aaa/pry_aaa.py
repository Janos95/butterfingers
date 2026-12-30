"""Source: https://huggingface.co/datasets/Jeon-hk/Battery_Prying_Dataset (dataset) | time range missing | Licence: MIT

Jeon-hk/Battery_Prying_Dataset RAL_AAA+D_419, MIT.
Native images_B 42,45,72 and images_A 42,72 (320x240). From 42:
silver end (170,70) to coil (294,147), ~3.28 px/mm along 44.5 AAA.
Slot left edge from (134,85) to (176,49). Project along cell axis
at the upper shoulder (181,53) vs (176,49), ~6 px, about 2 mm.
At centre the oblique sight line shows more dark space. Hidden plate
and button split this estimate 1 + 1.38 mm (+/-1 mm combined).
A42 disk ~55 px across vs recess 32, so ~90 mm. B72 tool ~40 px
vs cell end ~42 px, 9 mm blade. Thickness, friction, slot width,
mass and preload estimated. STAND-INS: fixed clamps for holding arm,
rigid wedge, fixed seat turns with guided working turn per check_coil.
"""
import numpy as np
from engine.compile import mat_quat
from engine.materials import loose


def pitch(a):
    c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


base=np.array([0,0,.024])
start=np.array([-.013,-.008,.054])
coil=dict(mass=.0005,mu=.28,friction=0.,stiffness=9806.65*.173,damping=.55,rest=0.,q0=.002)
scene=dict(task='pry_aaa',exposure=.48,holding=.006,
           title='Use the orange stick to free one end of the battery from the round holder. Leave the battery by the holder with that end raised clear of the recess.',
           objects=[dict(name='tool',model='spudger',at=start.tolist(),**loose('plastic',.006)),
                    dict(name='battery',model='battery_cell',at=base.tolist(),**loose('metal',.0115)),
                    dict(name='holder',model='battery_puck',at=base.tolist()),
                    dict(name='spring',model='battery_spring_contact',joints=dict(end=coil),
                         at=(base+[.0425,0,0]).tolist(),quat=mat_quat(pitch(-90)).tolist()),
                    dict(name='mat',model='battery_mat',at=[0,0,0])],
           views=[dict(eye=(.095,-.25,.224),target=(.022,0,.033),fov=33),
                  dict(eye=(-.1,-.22,.23),target=(.022,0,.033),fov=35)])


def success(r):
    R,p=r.frame('battery')
    ends=np.stack([p+R[:,0]*d for d in (.0019,.0437)])
    low=ends[:,2]-.00524*np.linalg.norm(R[2,1:])
    return dict(end_free=max(low)>.02965,stable=r.speed('battery')<.03,
                by_holder=np.linalg.norm(p-base)<.09,above_mm=(max(low)-.02965)*1000)
