"""Source: https://www.youtube.com/watch?v=uNVgg8a0UwQ | 7.9–11.9 s | Licence: CC BY

PlanToys, How well can you balance me? CC BY.
https://www.youtube.com/watch?v=uNVgg8a0UwQ 7.9–11.9 s.
Boat 100 px, depth of profile 28, giraffe 32 high and sheep 15 high.
Scale guessed at 192 mm across the hull. Side outlines only. Own Franka path. Spring jaw substitutes for wood flex.
"""
import numpy as np
from engine.materials import loose


def token(n,k,x,z,flip=0):
    return dict(name=n,model=('boat_animal',dict(kind=k)),at=[x*.001,0,z*.001],
                yaw=180*flip,**loose('wood',.018 if k!='leaf' else .023))


scene=dict(title='Use the wooden tongs to stand the two giraffes on the green leaf on the rocking boat, then stack the sheep between their heads. Keep the original load aboard and move the tongs clear.',
           task='boat_giraffes',exposure=.45,holding=.022,
           objects=[dict(name='boat',model='boat',at=[0,0,.00005],**loose('wood',.165)),
                    token('leaf','leaf',0,55.1),token('redL','red',-74,55.1),token('redR','red',74,55.1,1),
                    token('blueL','blue',-50,69.5),token('blueR','blue',50,69.5,1),
                    token('tallL','giraffe',-126,.1),token('tallR','giraffe',126,.1,1),
                    token('woolL','sheep',-193,.1),token('woolR','sheep',-243,.1),
                    dict(token('extraL','small',29,.1),at=[.029,-.047,.0001]),
                    dict(token('extraR','small',90,.1),at=[.090,-.047,.0001]),
                    dict(name='tongs',model='wood_tongs',at=[.136,0,.14],yaw=90,mass=.006,friction=.45,
                         joints={'spring':dict(mass=.006,friction=0.,damping=.002,stiffness=.6,rest=.05,mu=.45,q0=0.)}),
                    dict(name='table',model='wire_bench',at=[0,0,0])],
           views=[dict(eye=(.05,-.60,.28),target=(-.03,0,.09),fov=47),dict(wrist=1)])


def success(r):
    def at(n):
        return r.local(r.frame(n)[1],'boat')
    a,b=sorted((at(n) for n in ('woolL','woolR')),key=lambda p:p[2])
    def carried(n):
        # Look for the toy between the two tips during the lift.
        points=r.track(n)
        for i in np.flatnonzero(points[:,2]>.08)[::5]:
            u=r.local(points[i],'tongs',i)
            if abs(u[0])<.015 and abs(u[1])<.02 and -.12<u[2]<-.045:
                return True
        return False
    return dict(with_tongs=all(carried(n) for n in ('tallL','tallR','woolL','woolR')),
                standing=at("tallL")[0]*at("tallR")[0]<0 and all(.060<at(n)[2]<.077 and abs(at(n)[0])<.030 and abs(at(n)[1])<.017 and r.tilt(n)<18
                             for n in ('tallL','tallR')),
                stacked=a[2]>.088 and b[2]>a[2]+.020 and max(abs(a[0]),abs(b[0]),abs(a[1]),abs(b[1]))<.019,
                aboard=all(.049<at(n)[2]<.10 and abs(at(n)[1])<.026 for n in ('redL','redR','blueL','blueR','leaf')),
                let_go=r.distance("hand","boat")>.20 and r.distance("tongs","boat")>.18,
                balanced=r.tilt('boat')<20 and max(r.speed(n) for n in ('boat','tallL','tallR','woolL','woolR'))<.02)
