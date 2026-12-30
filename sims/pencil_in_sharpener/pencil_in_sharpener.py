"""Source: https://rh20t.github.io/ (dataset) | 0.1–23.3 s | Licence: CC BY-SA 4.0

Push a pencil into a sharpener that lies clamped on a table, its hole level.

Film: RH20T cfg1, episode 3167 (task 109, scene 5; Fang and others, CC BY-SA 4.0): a robot does it. Read from the pictures: pencil of 174 mm (290 px in the enlarged picture), 7.4 mm across its corners, point 17 mm; face of the
sharpener 42 x 47 mm. Guesses: hole of 8.1 mm (looks like 10 px), straight for 12 mm, then a cone of 17 mm; weights, friction, height of the hole (29 mm), places. The clamp is loose on the table and moves with the sharpener.
STAND-IN: the pencil weighs 60 g instead of 6, since the engine lets lighter things turn in the jaws while the hand moves; it is held all the time, so the weight does not matter. No blade and no shavings, turning is not asked for. The path is ours.
"""
import numpy as np
from engine.materials import loose

scene = dict(title='Push the pencil into the white sharpener until the point is fully inside and at least 3 mm of the painted shaft is in the hole',
             task='rh20t_cfg1_3167', clearance=.35,
             objects=[dict(name='pencil', model=('pencil',dict(ring=2)),at=[.442,-.158,.00375],yaw=48,**loose('wood',.06)),
                      dict(name='vise',model='sharpener',at=[.46,.092,.00005],**loose('metal',.86)),
                      dict(name='cube',model='pencil_cube',at=[.473,.026,.00005],yaw=7,**loose('wood',.004)),
                      dict(name='table',model='pencil_bench',at=[0,0,0])],
             views=[dict(eye=(.68,-.42,.385),target=(.407,-.018,.018),fov=53),
                    dict(eye=(.17,.09,.53),target=(.413,-.024,.016),fov=56)])


def success(r):
    R,t = r.frame('pencil')
    p = r.local(np.array([[.070,0,0],[.087,0,0]]) @ R.T+t,'vise')
    radial = np.hypot(p[:,0],p[:,2]-.029)
    return dict(inserted=p[0,1] > .003 and .020 < p[1,1] < .0293,
                aligned=radial[0] < .00055 and radial[1] < .0032,
                still=r.speed('pencil') < .03)
