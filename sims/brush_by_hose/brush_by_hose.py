"""Source: https://hd-epic.github.io/ | 325.62–328.24 s | Licence: CC BY-NC 4.0

HD-EPIC P02-20240211-100250 325.62–328.24 s.
CC BY-NC 4.0 (non-commercial), https://hd-epic.github.io/.
Right hand stores the long combination tool, left steadies the upright.
SLAM rays at 4 Hz from 324 s in the full 1408 square frames. Mat corner
(860,835), (850,839), (865,891), (887,897) in 7–10, residual <3 mm.
Rim centres (701,918), (703,905), (714,876) in 10,11,14 put rim
244 mm up. At this plane frame 10 outer 31 px ~52 mm, dark opening
~26 px or 43 mm, hose centre ~72 mm away. Tool length ~5.6 collars
in #7, bristle width ~1.45 collars. The fit itself is hidden. Assume
41.6 mm fitting on 43.1 bore (.75 radial), 31 depth to red shoulder.
STAND-INS: fixed vacuum for the other hand, rigid brush and latch.
"""
import numpy as np
from engine.compile import mat_quat
from engine.materials import loose


def lean(deg):
    c,s=np.cos(np.radians(deg)),np.sin(np.radians(deg))
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])


start=np.array([.086,.041,.098])
scene=dict(task='brush_by_hose',floor=-.212,exposure=.52,holding=.038,
           title='Seat the long brush tool fully in the storage cup beside the red hose, bristles up. Move the gripper clear of the brush.',
           objects=[dict(name='brush',model='vacuum_brush',at=start.tolist(),quat=mat_quat(lean(36)).tolist(),**loose('plastic',.125)),
                    dict(name='vacuum',model='upright_vacuum',at=[0,0,0])],
           views=[dict(eye=(.56,-.49,.46),target=(.015,0,.129),fov=49),
                  dict(eye=(.42,.4,.51),target=(.015,0,.129),fov=48)])


def success(r):
    R,p=r.frame('brush')
    top=p+R[:,2]*.030
    offset=max(np.linalg.norm(v[:2]) for v in (p,top))
    return dict(in_cup=offset<.00086 and R[2,2]>.997,down=-.0002<p[2]<.0018,
                released=np.linalg.norm(r.points('brush','hand'),axis=1).min()>.065,still=r.speed('brush')<.012,
                radial_mm=offset*1000,up_mm=p[2]*1000)
