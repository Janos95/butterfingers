"""Source: https://huggingface.co/datasets/pablovela5620/assembly101-720p/resolve/main/videos/av1-720-new/nusar-2021_action_both_9014-a23_9014_user_id_2021-02-02_142800/C10115_rgb_low.mp4 | 418–423 s | Licence: CC BY-NC 4.0

Assembly101 9014-a23, 418-423 s, CC BY-NC 4.0.
From the hand and overhead proportions estimate 20 x 11 cm car, 48 mm
wide engine. Assume 8 mm screw and 9.8 mm clearance bore, no locating
pins visible. Before screw, no screwdriver required. Simplified flat
hood, rigid wheels in lieu of steadying hand. Own motion.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='hotrod_blower',clearance=.9,exposure=.78,
    title='Set the silver engine flat on the blue car’s hood with the two tall pipes toward the headlights. Leave it straight and lined up for the screw through the center, then let go.',
    objects=[
        dict(name='car',model='hotrod',at=[-.04,.039,0],yaw=80,**loose('plastic',.28)),
        dict(name='engine',model='engine_blower',at=[-.144,-.125,0],yaw=7,**loose('plastic',.036)),
        dict(name='table',model='white_desk',at=[0,0,0]),
        dict(name='room',model='loft',at=[0,0,-.75])],
    views=[dict(eye=(-.39,-.42,.36),target=(0,0,.05),fov=44),
           dict(eye=(.22,-.48,.36),target=(0,0,.05),fov=45)])


def success(r):
    C,p=r.frame('car')
    B,q=r.frame('engine')
    x,y,z=(q-p)@C
    return dict(aligned=np.hypot(x,y)<.0009,flat=abs(z-.062)<.0008 and C[:,2]@B[:,2]>.999,
                straight=C[:,1]@B[:,1]>np.cos(np.deg2rad(4)),upright=r.tilt('car')<3,
                still=max(r.speed(o) for o in ('car','engine'))<.02,
                released=np.linalg.norm(r.points('engine','hand'),axis=1).min()>.04)
