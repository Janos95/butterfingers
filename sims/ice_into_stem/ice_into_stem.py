"""Source: https://huggingface.co/datasets/villekuosmanen/agilex_shovel_ice_into_cup (dataset) | 7–25.5 s | Licence: Apache-2.0

villekuosmanen/agilex_shovel_ice_into_cup, episode 0,
7–25.5 s (Apache 2.0). The loaded scoop lies on the ice. Lift, pour,
then set it back. Our Franka path uses a pinch near the handle end.

High view at 11.5 s: using 205 mm for the 145 px tall glass gives 66 mm
at its 47 px mouth, 155 mm tub, 82 mm scoop, about 150 mm between centres.
Perspective, bowl depth, handle section, ice count, sizes and masses
estimated. STAND-IN: the packed ice in the tub moves with it as one solid.
Five loose pieces in the scoop. Dry rigid pieces, no meltwater.
"""
import numpy as np
from engine.materials import loose

ICE = ['ice'+str(i) for i in range(5)]
scene = dict(
    title='Pour all five pieces of ice from the scoop into the wine glass without tipping it. Put the scoop back on the tub and let go.',
    task='ice_into_stem', exposure=.3,
    objects=[
        dict(name='scoop',model='ice_scoop',at=[0,0,.0703],**loose('plastic',.027)),
        dict(name='glass',model='ice_stem',at=[-.150,0,.0001],**loose('glass',.167)),
        dict(name='tub',model='tub',at=[0,0,.0001],**loose('plastic',.78)),
        *[dict(name=n,model='ice_chip',at=[x/1000,y/1000,.0725],**loose('plastic',.0054))
          for n,(x,y) in zip(ICE,[(-22,-11),(-21,11),(0,-11),(0,11),(22,0)])],
        dict(name='table', model=('table', dict(x0=-.45,x1=.45,y0=-.3,y1=.3)), at=[0,0,0]),
        dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
    views=[dict(eye=(-.14,-.53,.37),target=(-.02,0,.13),fov=48),dict(wrist=1)])


def success(r):
    def inside(n):
        p = r.points(n,'glass')
        return p[:,2].min()>.092 and p[:,2].max()<.205 and np.linalg.norm(p[:,:2],axis=1).max()<.040
    p = r.points('scoop','tub')
    x,y,z = r.frame('tub')[0].T @ (r.frame('scoop')[1]-r.frame('tub')[1])
    return dict(filled=all(inside(n) for n in ICE), upright=r.tilt('glass')<10 and r.tilt('tub')<10,
                back=np.hypot(x,y)<.074 and .068<p[:,2].min()<.083 and r.tilt('scoop')<25,
                released=np.linalg.norm(r.points('scoop','hand'),axis=1).min()>.035,
                still=max(r.speed(n) for n in ICE+['scoop','glass'])<.03, put_down=r.falls('scoop')<1.3)
