"""Source: https://hd-epic.github.io/ (dataset) | 1077.94–1080 s | Licence: CC BY-NC 4.0

HD-EPIC P07-20240531-101357 1077.94–1080 s,
CC BY-NC 4.0 non-commercial. Rear fitting visible at 977–978.35 s.
On the 1500 px wash frames the fitting spans ~116 of 195 px of back
width and projects ~22 px. Assume 100 mm wide (thumb ~20 mm), bridge
62 mm, projection 12 mm, gap 9 mm. Rack wire about 4% of width in
hanging frames. Sink below, drainer loose. Grasp front rim instead of
the full width. Scourer a rigid block. Franka path ours.
"""
import numpy as np
from engine.materials import loose

scene=dict(title='Hang the empty white caddy to the right of the other one on the same top wire. Both caddies should hang level with their rear lips fully over the wire and the hand clear.',
    task='second_cutlery_caddy',holding=.00308,exposure=.48,
    objects=[dict(name='empty',model='cutlery_bin',at=[.082,-.111,.218],yaw=-18,**loose('plastic',.113)),
             dict(name='other',model='cutlery_bin',at=[-.065,-.0045,.1571],**loose('plastic',.113)),
             dict(name='scourer',model='scourer',at=[-.069,-.050,.0362],**loose('foam',.029)),
             dict(name='rack',model='drainer',at=[0,0,.00002],**loose('metal',.83)),
             dict(name='sink',model='cutlery_sink',at=[0,0,0])],
    views=[dict(eye=(.23,-.655,.48),target=(0,-.035,.136),fov=46),dict(wrist=1)])


def success(r):
    def seat(name):
        R,t=r.frame(name)
        ends=r.local(t+np.array([[-.030,.0045,-.007],[.030,.0045,-.007]])@R.T,'rack')
        return (np.all(abs(ends[:,0])<.138) and np.all(abs(ends[:,1])<.0032)
                and np.all(abs(ends[:,2]-.150)<.0018) and r.tilt(name)<6)
    x=r.local([r.frame(n)[1] for n in ('empty','other')],'rack')[:,0]
    hand=r.local(r.frame('hand')[1],'empty')
    return dict(empty_seated=seat('empty'),other_seated=seat('other'),right=x[0]>x[1],
                still=max(r.speed(n) for n in ('empty','other','rack'))<.01,
                released=np.linalg.norm(hand-np.clip(hand,[-.05,-.09,-.124],[.05,.012,0]))>.04)
