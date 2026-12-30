"""Source: https://hd-epic.github.io/ (dataset) | 392–410 s | Licence: CC BY-NC 4.0

HD-EPIC P03-20240218-144430 392–410 s (CC BY-NC 4.0, non-commercial).
Basket ~40 px vs ~195 px basin width. Estimate 82 mm in 396 mm.
Hidden centre post, 9.1 mm bore, perforations and starting lean estimated.
Dry placement only after rinsing. No running water, scraps, or sealing test.
"""
import numpy as np
from engine.materials import loose

lean = np.arctan2(9,20)
scene = dict(title='Set the silver basket strainer all the way into the sink drain, level and centered, and let go.',
             task='sink_basket', clearance=.55,
             objects=[dict(name='basket',model='sink_strainer',at=[.45,-.079,.004*np.sin(lean)+.00005],
                           quat=[0,np.sin(lean/2),0,np.cos(lean/2)],**loose('metal',.058)),
                      dict(name='sink',model='basin',at=[.45,.058,0])],
             views=[dict(eye=(.81,.015,.54),target=(.45,-.01,0),fov=38),
                    dict(eye=(.56,.29,.57),target=(.45,-.01,0),fov=40)])


def success(r):
    R,t = r.frame('basket')
    pin = t + np.array([[0,0,0],[0,0,.009]]) @ R.T
    return dict(centered=np.linalg.norm(pin[:,:2]-[.45,.058],axis=1).max()<.0006,
                seated=abs(t[2]+.019)<.00065, level=R[2,2]>.9997,
                released=np.linalg.norm(r.points('basket','hand'),axis=1).min()>.020,
                still=r.speed('basket')<.02)
