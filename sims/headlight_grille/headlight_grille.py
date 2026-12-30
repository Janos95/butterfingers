"""Source: https://assembly-101.github.io/ (dataset) | 217–224 s | Licence: CC BY-NC 4.0

Assembly101 a26, 9025, 217–224 s. CC BY-NC 4.0, non-commercial.
Overhead C10115 and front C10118. 340 px chassis vs 145 px crossbar
in enlarged overhead, assuming a ~21 cm toy. 36 mm lamp offset and
24 mm back to screw inferred. Hidden hole depth, fit and masses estimated.
The second hand steadies the chassis in the film. Both parts here are
loose. Driver beside the front wheel is a rigid prop. Before fastening.
"""
import numpy as np
from engine.materials import loose

scene = dict(title='Seat the cream front grille with both headlights on the bare car chassis. Leave both ends flush and the center screw hole lined up, then let go.',
             task='headlight_grille', clearance=.6,
             objects=[dict(name='grille',model='grille',at=[.546,-.031,.00005],yaw=-26,**loose('plastic',.023)),
                      dict(name='car',model='car_chassis',at=[.461,.051,.00005],yaw=-5,**loose('plastic',.104)),
                      dict(name='driver',model='car_driver',at=[.371,-.075,.00005],yaw=-31,**loose('plastic',.109)),
                      dict(name='table',model='car_table',at=[0,0,0])],
             views=[dict(eye=(.77,.21,.47),target=(.416,0,.012),fov=44),
                    dict(eye=(.52,-.36,.48),target=(.42,.012,.018),fov=48)])


def success(r):
    R,t = r.frame('grille')
    holes = np.array([[0,-36,0],[0,36,0],[-24,0,0]])
    p = r.local(holes*.001 @ R.T+t,'car')*1000
    err = np.linalg.norm(p[:,:2]-holes[:,:2],axis=1)
    return dict(ends_aligned=err[:2].max()<.68, screw_aligned=err[2]<.68,
                flush=abs(p[:,2]-7).max()<.55, upright=r.tilt('car')<5,
                still=max(r.speed('car'),r.speed('grille'))<.02,
                released=np.linalg.norm(r.points('grille','hand'),axis=1).min()>.02)
