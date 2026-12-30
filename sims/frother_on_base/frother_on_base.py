"""Source: https://hd-epic.github.io/ (dataset) | 177.2–179 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240202-110250 177.2–179 s,
CC BY-NC 4.0, non-commercial. The empty jug comes from the sink, already
in hand, lid beside the base. Own Franka path by the lip (human spans
the full diameter). Approximate from a mug and the round lid in the last
frames: jug 88 x 161, disc 102 x 16, silver band 30 mm. Hidden underside:
assume round connector 23 mm across, 10 mm high, .7 mm radial play.
Stand-ins: no electrical contact springs or flex, no whisk, plain surfaces.
"""
import numpy as np
from engine.materials import loose

scene = dict(task='frother_on_base', exposure=.85, clearance=.7, holding=.006,
    title='Set the black milk frother upright on its round power base so the bottom sits flush, then let go.',
    objects=[
        dict(name='jug',model='frother',at=[.135,-.073,.085],**loose('metal',.43)),
        dict(name='base',model='power_base',at=[0,0,0],**loose('plastic',.15)),
        dict(name='lid',model='frother_lid',at=[.018,-.155,0],**loose('plastic',.047)),
        dict(name='cup',model='mug',at=[-.153,-.094,0],yaw=165,**loose('glaze',.24)),
        dict(name='counter',model='milk_counter',at=[0,0,0]),
        dict(name='room',model='loft',at=[0,0,-.82])],
    views=[dict(eye=(.39,-.37,.39),target=(.02,-.03,.11),fov=43),
           dict(eye=(-.18,-.45,.39),target=(0,0,.1),fov=43)])


def success(r):
    R,p=r.frame('jug')
    B,q=r.frame('base')
    x,y,z=(p-q)@B
    return dict(seated=np.hypot(x,y)<.001 and abs(z-.016)<.001,
                upright=r.tilt('jug')<2 and r.tilt('base')<2,
                still=max(r.speed('jug'),r.speed('base'))<.02,put_down=r.falls('jug')<1.3,
                released=np.linalg.norm(r.points('jug','hand'),axis=1).min()>.04)
