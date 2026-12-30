"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 0–79 s | Licence: Apache-2.0

ABC-130k val 910, pack the chocolate, Apache-2.0, 0–79 s.
Left wrist, 58 s at native 224: 4x4 grid, pitch ~22 px and chocolates
~17–20 px wide. Assume minis, pitch 17.6 mm. Depth estimated. Stand-ins:
rigid molded insert and sweets, staged flat on the mat, cover outside up,
one gripper instead of tongs and the second hand.
"""
import numpy as np
from engine.materials import loose

pieces=['milk','dark','foil','berry','nut','stripe']
starts=[(-86,102),(0,102),(86,102),(-86,60),(0,60),(86,60)]
scene=dict(task='praline_tin',exposure=.48,physics=dict(iterations=10,relax=4),
    title=('Pack all six chocolates in the blue tin, each lying flat on the bottom of a separate well with its decoration facing up. '
           'Leave the tin upright with the lid fully seated on all four sides and let go.'),
    objects=[dict(name='tin',model='praline_tin',at=[-.052,-.043,0],**loose('plastic',.078)),
             *[dict(name=n,model='praline_'+n,at=[x*.001,y*.001,.001],**loose('plastic',.006))
               for n,(x,y) in zip(pieces,starts)],
             dict(name='cover',model='praline_cover',at=[.068,-.043,0],**loose('plastic',.031)),
             dict(name='bench',model='praline_table',at=[0,0,0])],
    views=[dict(eye=(.24,.19,.426),target=(0,.018,.011),fov=42),
           dict(eye=(-.31,.071,.26),target=(0,.018,.011),fov=54)])


def success(r):
    def footprint(n,points):
        A,p=r.frame(n)
        return r.local(p+.001*np.array(points)@A.T,'tin')*1000

    def square(x,y):
        return [[i*x,j*y,0] for i in (-1,1) for j in (-1,1)]

    wells=set()
    for n in pieces:
        shape=([[7.6*np.cos(t),7.6*np.sin(t),0] for t in np.arange(16)*np.pi/8]
               if n in ('berry','nut') else square(7,7.6))
        a=footprint(n,shape)
        cell=np.floor(a[:,:2].mean(axis=0)/17.6)
        if (abs(cell+.5).max()<2 and abs(a[:,:2]-17.6*(cell+.5)).max()<8.95
                and abs(a[:,2]-4).max()<1.6 and r.tilt(n)<10):
            wells.add(tuple(cell))
    lid=footprint('cover',square(39,39))
    names=['tin','cover',*pieces]
    return dict(seated=len(wells)==6,upright=r.tilt('tin')<4,
                closed=abs(lid[:,:2]).max()<40.9 and abs(lid[:,2]-8).max()<1.3 and r.tilt('cover')<4,
                still=max(r.speed(n) for n in names)<.02,clear=r.released(*names,hands=('hand',),clearance=.01))
