"""Source: https://huggingface.co/datasets/LeRobot-worldwide-hackathon/141-Electrify-open_alligator (dataset) | 15.5–31.4 s | Licence: Apache-2.0

LeRobot-worldwide-hackathon/141-Electrify-open_alligator,
episode 10, 15.5–31.4 s (Apache 2.0). The robot closes the red handles to
open the teeth, carries the free end of the red lead to the lamp and releases.
From the overhead strip, about 60 pixels per AA cell (50.5 mm), lamp board
82 x 40, terminals 51 apart and 70 behind battery, clamp 52 x 27 mm.
Assume 1.6 mm brass tab, 3 mm cord, spring preload 0.025 Nm and slope
.11 Nm/rad, roughly 3 N at the handle for 6 mm opening. Taped parts
and the three already attached clamps fixed, remote green wire omitted.
Our Franka path squeezes 18 mm behind the pivot and releases around the
1.6 mm tab. Both rows of teeth must touch opposite faces at rest with
the hand clear. Mechanical grip only, no electrical continuity test.
"""
import numpy as np
from engine.materials import hinge

START = [.097,-.011,.00506]
TAB = np.array([0.,.084,.013])
scene=dict(title='Clip the loose red alligator clip onto the free metal tab on the lamp board and let go.',
           task='Electrify-open_alligator_ep10', exposure=.5,
           objects=[dict(name='clip',model='red_clip',at=START,mass=.006,friction=.7,roll=.0005,
                         joints=dict(lever=hinge(.004,.02,'fold',stiffness=.11,rest=-.23,mu=.7))),
                    dict(name='board',model='circuit',at=[0,0,0])],
           cables=[dict(name='lead',radius=.0015,density=.012,EI=1.9e-5,step=.009,friction=.5,rgb=(.82,.05,.04),
                        start=dict(to='clip',at=[.028,.008,0],dir=[1,0,0]),
                        points=[(.155,-.003,.002),(.21,-.002,.0016),(.25,-.032,.0016),(.256,-.082,.0016),
                                (.21,-.144,.0016),(.128,-.152,.0016),(.076,-.102,.0016)],
                        end=dict(to='world',at=[.054,-.024,.006],dir=[.4,-.916,0]))],
           views=[dict(eye=(.27,-.32,.40),target=(.04,.04,.01),fov=42),dict(wrist=1)])


def success(r):
    # For a bite, the fixed and moving serrations must lie on opposite
    # sides of the tab with contact along its finite width and height.
    a = r.angle('clip/lever')
    x = np.linspace(-.024,-.018,7)
    checks=[]
    for name,side in [('clip',1),('clip/lever',-1)]:
        R,t=r.frame(name)
        p=t+x[:,None]*R[:,0]-TAB
        near=p[(abs(p[:,0])<.0055)&(abs(p[:,2])<.009)]
        checks.append(len(near)>0 and np.min(abs(near[:,1]-side*.0008))<.0007)
    return dict(both_jaws=all(checks),open_on_metal=a>1.,still=r.speed('clip')<.015,
                released=np.linalg.norm(r.points('clip','hand'),axis=1).min()>.03,angle_deg=a)
