"""Source: https://huggingface.co/datasets/tlpss/ur5e-put-cb-on-din-joints (dataset) | 0–28 s | Licence: Apache-2.0

tlpss/ur5e-put-cb-on-din-joints, Apache-2.0, episode 45, 0–28 s.
Width 35 mm from closed gap at 11 s. Length 82 mm and rail length 170 mm
from wrist proportions, case heights estimated. 35 x 7.5 mm rail fixed
to the board. Hidden geometry inferred: 1 mm steel, fixed lip and a 4 mm
spring slide with 1.8 mm overlap, 1 N preload. Mass and spring estimated.
STAND-IN: switches fixed, terminal recesses represented by screw heads.
The recorded 10 Hz TCP replay (estimated 14 mm pad offset, YAM hand) lifts
the breaker but loses the fit on release. At 21 s its centre is 25 mm
across the rail from target. Own Franka path presses while holding the case,
where the real arm lets go and presses separately.
"""
import numpy as np
from engine.materials import loose

scene = dict(task='breaker_on_rail', title='Clip the white circuit breaker onto the metal rail with both edges of the rail caught underneath it, then let go.',
             exposure=.85, floor=-.74, objects=[
                 dict(name='breaker', model='circuit_breaker', at=[.003,.112,.0001], yaw=-78,
                      joints=dict(foot=dict(mass=.006, stiffness=900., rest=-.0012, damping=.45, friction=.15, mu=.25)), **loose('plastic',.19)),
                 dict(name='rail', model='din_rail', at=[0,0,0]),
                 dict(name='board', model=('breaker_bench',dict(mat=False)), at=[0,0,0]),
                 dict(name='room', model=('case_room',dict(back=.55)), at=[0,0,-.741])],
             views=[dict(eye=(.29,-.41,.35),target=(0,.045,.04),fov=45)])


def success(r):
    M, o = r.frame('breaker')
    # Project both rail lips into the breaker at both ends of each hook.
    # Either way round works. Partial engagement at a rail end counts.
    sign = 1 if M[1,1] >= 0 else -1
    cx = np.clip(o[0], -.084, .084)
    edges = r.local(np.array([[cx,sign*.0175,.007],[cx,-sign*.0175,.007]]), 'breaker')
    slide = r.angle('breaker/foot')
    return dict(hooked=.0157 < edges[0,1] < .0183,
                latched=.0157+slide < -edges[1,1] < .0186+slide,
                in_channel=np.all((edges[:,2] > .0051) & (edges[:,2] < .0063)),
                supported=abs(edges[:,0]).max() < .015, flat=r.tilt('breaker') < 3,
                still=r.speed('breaker') < .02,
                released=np.linalg.norm(r.points('breaker','hand'),axis=1).min() > .025,
                travel_mm=1000*slide, height_mm=1000*o[2])
