"""Source: https://hd-epic.github.io/ (dataset) | 13.5–18.1 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240202-110250, 13.5–18.1 s CC BY-NC 4.0.
Native 1408 square at 13.88 s, capsule foil ~34 px (37 mm assumed),
shelf ~113 x 105 and higher mug ~137 across. At 14.63 s seated
mug ~122 vs ~156 across lever. Estimate 82 mm cup, 94 mm shelf.
The loading hand hides the throat: estimated 32 mm body slot and
40 x 5 mm flange channel. Rigid foil. Shutter coupled to bail as
a single hinge, no pump, piercing or switch. Friction hinge replaces
steadying hand. Mug starts set down to free the one arm.
"""
import numpy as np
from engine.materials import hinge,loose

scene=dict(task='mug_and_capsule',exposure=.50,
           title='Leave the tall mug upright under the spout with the little shelf folded up. Seat the bronze capsule in the top slot and close the black lever over it. Let go of both.',
           objects=[dict(name='mug',model='tall_mug',at=[.16,-.211,.00003],**loose('glaze',.235)),
                    dict(name='pod',model='bronze_pod',at=[-.165,-.016,.00003],**loose('metal',.007)),
                    dict(name='brewer',model='capsule_brewer',at=[0,0,0],
                         joints=dict(shelf=hinge(.053,.091,friction=.038,damping=.006),
                                     lever=hinge(.095,.157,friction=.135,damping=.019)))],
           views=[dict(eye=(.49,-.72,.59),target=(.035,-.067,.13),fov=47)])


def success(r):
    U,p=r.frame('pod')
    R,m=r.frame('mug')
    axis=U[:,2]
    rim=np.linalg.norm(p-[0,.041,.200])
    offset=np.linalg.norm((m+.105*R[:,2])[:2]-[0,-.054])
    shelf=r.angle('brewer/shelf')
    lever=r.angle('brewer/lever')
    return dict(cup=offset<.019 and abs(m[2])<.002 and R[2,2]>.998,
                capsule=rim<.004 and axis[1]<-.98,closed=abs(lever)<3,
                folded=shelf>83,rest=max(r.speed('mug'),r.speed('pod'))<.01,
                released=min(r.distance('hand',n) for n in ['mug','pod'])>.115,
                lip_mm=rim*1000,cup_mm=offset*1000,shelf_deg=shelf,lever_deg=lever)
