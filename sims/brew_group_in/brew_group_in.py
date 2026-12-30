"""Source: https://www.youtube.com/watch?v=hwFgeaUafaQ | 73–77 s | Licence: CC BY

Gaggia Milano, HOW TO CLEAN THE BREW GROUP,
https://www.youtube.com/watch?v=hwFgeaUafaQ (CC BY), 73–77 s.
Full 1280x720 at 27.5 s. Cadorna Prestige 260 x 380 x 440 per
https://www.gaggia.com/automatic-machines/cadorna-prestige/
At bay height 130..636 over 380 mm. Unit 253..485 ~174 mm tall,
yellow centre y428 ~155 mm up. 65.5 s 565 px tall, side width
306 px ~94 mm, hook projection 56 px ~17 mm. 73.5 to 76.5 s
yellow centre slides from x795 to 675 (46 px diameter, oblique).
Start in hand with hook already up and drive neutral. Door wide open.
Internal runners, coupling and keeper hidden. Estimate 1 mm per
side on guides, 2 at drive (finder). Spring, mass and handle depth
estimated. STAND-INS: rigid neutral drive, fixed door, sliding spring
hook instead of the concealed linkage. Own Franka path.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat


def turn(x):
    a = np.radians(x)
    return np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])


start = np.array([.018,-.132,.137])
grip = np.array([.0185,-.020,.100])
angle = 3.
scene = dict(task='brew_group_in',holding=.042, floor=-.74,exposure=.68,
             title='Slide the black brew unit into the open side of the coffee machine until it locks and let go',
             objects=[dict(name='machine', model='coffee_brewer', at=[0,0,0]),
                      dict(name='unit', model='brew_group',at=start.tolist(),quat=mat_quat(turn(angle)).tolist(),
                           **loose('plastic',.455),
                           joints=dict(catch=dict(mass=.009,stiffness=640.,rest=-.0015,friction=.2,
                                                  damping=2.,mu=.25)))],
             views=[dict(eye=(-.41,-.68,.45),target=(0,-.015,.186),fov=55),
                    dict(eye=(.31,-.63,.32),target=(0,0,.19),fov=52)])


def success(r):
    rot,p = r.frame('unit')
    shaft = rot.T @ (np.array([0,.082,.1555])-p)
    hook = r.frame('unit/catch')
    edge = hook[1]+hook[0] @ [.05,0,.019]
    return dict(coupled=abs(shaft[0]) < .0021 and abs(shaft[2]-.044)<.0021 and .080 < shaft[1] < .083,
                latched=edge[1]>.075 and edge[2]>.238 and r.angle('unit/catch')<.001,
                straight=rot[1,1]>.999 and rot[2,2]>.999,
                still=r.speed('unit')<.01, released=np.linalg.norm(r.points('unit','hand'),axis=1).min()>.035,
                depth_mm=1000*p[1],catch_mm=r.angle('unit/catch')*1000)
