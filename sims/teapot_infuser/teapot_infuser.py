"""Source: https://hd-epic.github.io/ (dataset) | 87.5–90.5 s | Licence: CC BY-NC 4.0

HD-EPIC P03-20240216-084005 87.5–90.5 s, CC BY-NC 4.0, non-commercial.
At 1408 square the filter is about 82 x 110 px in the foreground;
pot 115 x 93 and cabinet opening 440 x 280 in the shelf plane.
Assume a 128 mm pot, 58 mm strainer plus 70 mm rolled rim. Internal
bore 60.8 mm inferred. Start with basket in hand and lid already open,
estimated hinge stop just over centre instead of a supporting finger.
Fine screen drawn solid, surrounding crockery part of the cupboard.
"""
import numpy as np
from engine.materials import hinge, loose

scene=dict(task='self_a2_4',holding=.058,exposure=.74,
    title='Put the steel tea infuser all the way inside the mint green teapot and leave the lid closed flat over it. Leave the pot upright on the shelf and the hand clear.',
    objects=[dict(name='basket',model='mesh_infuser',at=[.082,-.169,.118],**loose('metal',.034)),
             dict(name='pot',model='mint_teapot',at=[0,0,0],**loose('glaze',.43),
                  joints=dict(lid=hinge(.036,.084,friction=.0009,damping=.0018))),
             dict(name='shelf',model='top_cupboard',at=[0,0,0])],
    views=[dict(eye=(.425,-.283,.17),target=(0,-.057,.115),fov=52),
           dict(eye=(-.266,-.36,.291),target=(.026,-.088,.126),fov=55)])


def success(r):
    R,p=r.frame('basket')
    A,q=r.frame('pot')
    top=r.local(p+R[:,2]*.077,'pot')
    return dict(in_pot=np.linalg.norm(top[:2])<.0016 and R[:,2]@A[:,2]>.999,
                seated=abs(top[2]-.104)<.00065,closed=abs(r.angle('pot/lid'))<1,
                upright=r.tilt('pot')<3 and abs(q[2])<.001 and q[1]>-.107,
                still=max(r.speed(n) for n in ('basket','pot','pot/lid'))<.02,
                released=r.distance('hand','basket')>.14)
