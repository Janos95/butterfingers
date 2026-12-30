"""Source: https://huggingface.co/datasets/freddie007/GigaHands (dataset) | 2.7–10.6 s | Licence: CC BY-NC 4.0

GigaHands p013-makeup 035, 2.7–10.6 s, CC BY-NC 4.0, 025_cam0 and 007_cam1.
The left hand holds the tube still, here fixed upright. The other starts
with the wand. My Franka path. From the overhead view, cap about 2.2
widths long, exposed wand about 3.4. Assume 18 mm diameter from fingers.
Hidden neck, mass, 3 mm pitch and runout estimated. The brush is a rigid
envelope of compressed bristles with .35 mm radial play in the wiper.
Dry case, no makeup. The cap and tube have real mating helical ridges.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat
from scipy.spatial.transform import Rotation


def turn(yaw, lean):
    return Rotation.from_euler("ZX", [yaw, lean], degrees=True).as_matrix()


scene=dict(task='mascara_wand',holding=.018,clearance=.35,start_over='path first',exposure=.67,
    title='Close the silver mascara tube with the pink wand. The cap should sit straight and flush against the tube.',
    objects=[
        dict(name='wand',model='mascara_wand',at=[-.046,-.022,.158],quat=mat_quat(turn(100,14)).tolist(),**loose('plastic',.011)),
        dict(name='tube',model='mascara_tube',at=[0,0,0]),
        dict(name='table',model='work_table',at=[0,0,0]),
        dict(name='room',model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)),at=[0,0,-.75])],
    views=[dict(eye=(.16,-.273,.234),target=(-.018,0,.094),fov=38),
           dict(eye=(-.19,-.19,.31),target=(-.015,0,.102),fov=40)])


def success(r):
    R,t=r.frame('wand')
    return dict(centered=np.linalg.norm(t[:2])<.00056,
                flush=abs(t[2]-.073)<.00043, straight=R[2,2]>np.cos(np.radians(2.5)),
                still=r.speed('wand')<.02)
