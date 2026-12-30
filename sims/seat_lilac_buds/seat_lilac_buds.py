"""Source: https://huggingface.co/datasets/Xense/earbud_case_insertion_teleop_0515 (dataset) | 16–41 s | Licence: Apache-2.0

Xense earbud_case_insertion_teleop_0515 ep 0 16–41s (Apache 2.0).
TCP pickup spacing 81 mm and releases 47 mm. Case approximately 4 head
widths in wrist frame at 22s. Estimate 17 mm heads, stems 7.6 mm by 18,
socket play .6 radial. Case centre from mean of release points
at 27 and 37 s, fixed at one height although the supporting hand moves.
The right TCP state at 16–41 s is rotated 90 deg about Z, translated
(-49,-640,-8) mm, first two rotation vectors interpreted as pad Y and X,
100 mm full opening assumed. The recording hand is unavailable. The
substitute free gripper carries the first bud but hits the rim at 25.5 s
(stem 9 mm off in X, 6 mm in Y), leaving it across the case at release.
The Franka uses its own path, leaning away from the lid for pickup two.
The stand replaces the supporting arm, no magnetic
pull. Hinge drag, bore depths, board details, masses and materials inferred.
"""
import numpy as np

scene = dict(task='seat_lilac_buds', exposure=.6, clearance=.6, start_over='path first',
    title='Seat both lilac earbuds stem first in their matching sockets in the charging case, close the lid and let go.',
    objects=[
        dict(name='right',model=('lilac_earbud',dict(side=1)),at=[.096,.040,-.0179],yaw=-27,mass=.005,friction=.38),
        dict(name='left',model=('lilac_earbud',dict(side=-1)),at=[.015,.047,-.0179],yaw=32,mass=.005,friction=.38),
        dict(name='case',model='earbud_cradle',at=[-.098,0,.092],
             joints=dict(lid=dict(mass=.012,friction=.0025,damping=.0008))),
        dict(name='desk',model='earbuds_fixture',at=[0,0,0])],
    views=[dict(eye=(.15,-.34,.39),target=(0,.02,.07),fov=42),
           dict(eye=(-.1,-.24,.43),target=(0,.02,.07),fov=42)])


def success(r):
    out = {}
    for name,s in [('right',1),('left',-1)]:
        R,p = r.frame(name)
        tip = r.local(p,'case')*1000
        bulb = tip + R @ [-3*s,0,24]
        out[name+'_seated'] = (np.linalg.norm(tip[:2]-[23*s,0]) < 1 and
                                2.6 < tip[2] < 4.2 and np.linalg.norm(bulb[:2]-[20*s,0]) < 1.7)
    return dict(out, shut=abs(r.angle('case/lid')) < 3,
                still=max(r.speed(n) for n in ('left','right','case/lid')) < .025,
                released=np.linalg.norm(r.points('case/lid','hand'),axis=1).min() > .03)
