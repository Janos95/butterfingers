"""Source: https://rh20t.github.io/ (dataset) | 0.1–21.3 s | Licence: CC BY-SA 4.0

RH20T cfg4 ep1798 task112 scene5 (Fang et al., CC BY-SA 4.0).
First view enlarged: 22 px blade spacing assumed 12.7 mm, puck 178 px,
adapter 56 px, adjacent button stand 155 px. Four paired outlets inferred,
hidden contacts and depths guessed. Loose charger upright with pins in the seam between the two button boxes.
Elastic bronze leaves, estimated preload. Own Franka path. Screen electronics and button actuation outside task.
"""
import numpy as np
from engine.materials import loose, MU
from engine.spring_contacts import contact_bank

scene = dict(title='Plug the white phone charger fully into the round white socket, then let go.',
             task='round_charger',clearance=.35,
             objects=[dict(name='charger',model='phone_adapter',at=[.336,.048,.05615],**loose('plastic',.034)),
                      dict(name='stop',model=('charger_controls',dict(red=True)),at=[.336,.0926,.00005],**loose('plastic',.265)),
                      dict(name='go',model=('charger_controls',dict(red=False)),at=[.336,.0034,.00005],**loose('plastic',.265)),
                      dict(name='socket',model='round_socket',at=[.453,.018,.00005],yaw=-23,**loose('plastic',.124)),
                      dict(name='phone',model='phone',at=[.619,-.106,.00005],yaw=-36,**loose('glass',.17)),
                      dict(name='table',model='phone_bench',at=[0,0,0])],
             cables=[dict(name='usb',radius=.0016,density=.018,EI=8e-5,friction=.5,step=.009,rgb=(.91,.91,.9),
                          start=dict(to='charger',at=[0,0,.064],dir=[0,0,1]),
                          end=dict(to='phone',at=[0,-.078,.004],dir=[0,-1,0]),
                          points=[[.336,.048,.156],[.342,.046,.178],[.358,.041,.194],[.378,.032,.2],[.404,.017,.195],[.441,.002,.162],[.475,-.045,.090],[.49,-.075,.044],
                                  [.497,-.14,.002],[.51,-.212,.002],[.55,-.205,.003]]),
                     dict(name='power',radius=.0036,density=.057,EI=.0004,friction=.5,step=.012,rgb=(.88,.88,.88),
                          start=dict(to='socket',at=[.035,.035,.012],dir=[1,1,0]),
                          points=[[.554,.066,.004],[.632,.13,.004],[.73,.28,.004]])],
             views=[dict(eye=(.45,-.4,.46),target=(.46,-.012,.03),fov=51),
                    dict(eye=(.68,.32,.49),target=(.46,-.01,.026),fov=55)])


def success(r):
    R,t = r.frame('charger')
    blades = np.array([[x,y,z] for x in (-6.35,6.35) for y in (-3,3) for z in (-15.9,0)])
    p = 1000*r.local(blades*.001 @ R.T+t,'socket')
    def fits(a):
        c,s = np.cos(a),np.sin(a)
        xy = p[:,:2] @ [[c,-s],[s,c]]
        return (np.max(abs(abs(xy[:,0])-6.35)) < .45 and np.max(abs(abs(xy[:,1])-32)) < 3.65
                and np.ptp(xy[:,1]) < 7.3 and np.ptp(xy[:,0]) > 12)
    return dict(seated=np.max(abs(p[:,2]-blades[:,2]-26))<.8,
                in_slots=fits(0) or fits(np.pi/2), still=r.speed('charger')<.025, released=np.linalg.norm(r.points('charger','hand'),axis=1).min()>.02)


def contacts():
    bronze = dict(young=110e9, density=8800, nu=.34, mu=MU['metal'], radius=.00025)
    result = []
    for i in range(4):
        a = np.radians(-23+90*i)
        normal = np.array([np.cos(a), np.sin(a), 0])
        centre = [.453,.018,.01905]+.032*np.cross(normal, [0,0,1])
        result.extend(contact_bank(f'outlet_{i}', [centre+x*normal for x in (-.00635,.00635)],
                                   [0,0,-1], normal, gap=.0013, length=.015, width=.006,
                                   thickness=.0003, material=bronze, parent='socket', across_cells=1))
    return result


scene['sheets'] = contacts()
