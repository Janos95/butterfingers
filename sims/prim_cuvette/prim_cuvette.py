"""Source: https://tube-numerique-educatif.apps.education.fr/videos/watch/02090b70-08ad-48ea-9ffc-8ca3e1fa0f62 | 77.2–82.6 s | Licence: CC BY

drane_site_lyon, Utiliser un spectrophotomètre (CC BY),
77.2–82.6 s, hands only. Start at ~78.35 s with a 30° lean, Franka grasps the other pair of faces to clear the raised lid,
(~48 px horizontal from base to grip). In 1920x1080 at 80.55 s the seated 12.5 mm
rim is 33 px across near (1152,715), shaft x1118..1190, y600..823
(~27 x 92 mm allowing for the 30 px projected depth of the rim).
Even gamma lifted, the square socket is black and its subpixel play
cannot be resolved. Assume 13.1 mm unchamfered, .30 mm each side,
15 mm below the lip. Retention leaf represented by a sprung shoe,
force and seat depth estimated. Sealed rigid sample, frosted grip
faces, simplified keyboard and housing. Franka path our own.
"""
import numpy as np
from engine.materials import loose, hinge

scene = dict(task='prim_cuvette',floor=-.73,holding=.0125,exposure=.52,
    title='Seat the cuvette fully in the black shaft with its clear faces perpendicular to the arrow. Leave the blue lid closed and let go.',
    objects=[dict(name='cell',model='cuvette',at=[0,-.011,.126823085],quat=[0,.258819045,0,.965925826],**loose('plastic',.006)),
             dict(name='meter',model='cuvette_meter',at=[0,0,0],
                  joints={'lid':hinge(.074,.125),
                          'leaf':dict(mass=.002,stiffness=450.,rest=0.,damping=.65,friction=.001,mu=.22)})],
    views=[dict(eye=(-.33,-.385,.49),target=(-.012,.016,.123),fov=37),
           dict(eye=(-.22,-.31,.58),target=(0,0,.125),fov=40)])


def success(r):
    R,p = r.frame('cell')
    err = np.abs([p[:2],(p+.024*R[:,2])[:2]]).max()
    return dict(in_socket=err<.00043,down=abs(p[2]-.052)<.001,
                upright=R[2,2]>np.cos(np.radians(2)),aligned=abs(R[0,0])>np.cos(np.radians(3)),
                closed=abs(r.angle('meter/lid'))<2,still=r.speed('cell')<.012,
                released=np.linalg.norm(r.points('cell','hand'),axis=1).min()>.05,
                error_mm=err*1000,height_mm=p[2]*1000,lid_deg=r.angle('meter/lid'))
