"""Source: https://huggingface.co/datasets/zhicao/EgoForce (dataset) | 51–118 s | Licence: CC BY-NC 4.0

EgoForce GWJ_5045_E_04 shelf assembly 51–118 s, CC BY-NC 4.0.
Film strip, 93.6 s: four equally spaced rails, about 3.4 times the side
width in perspective. Nominal 13 mm tubing shortened from ~600 to 350 mm
for arm reach. The two legs on each end are already fitted. Socket depths,
lip chamfers and diametral play inferred. Rigid clearance fit, so retention
comes from friction where a cantilevered tube bears against the socket.
"""
import numpy as np
from engine.materials import loose

rails=['rail'+str(i) for i in range(4)]
starts=(-187,187,-261,261)
slots=(-108,-36,36,108)
scene=dict(task='shoe_rails',hands=2,head=[0,-.72,.64],exposure=.47,
    title=('Assemble the shoe rack with all four silver tubes joining the two black sides. Both ends of every tube must be pushed all the way to the bottoms of the matching sockets. '
           'Leave the sides upright and parallel with all four feet on the table, and let go.'),
    objects=[dict(name='west',model='shoe_side',at=[-.159,0,0],**loose('plastic',.195)),
             dict(name='east',model='shoe_side',at=[.258,0,0],quat=[0,0,1,0],**loose('plastic',.195)),
             *[dict(name=n,model='shoe_rail',at=[.063,y*.001,.0185],**loose('metal',.037))
               for n,y in zip(rails,starts)],dict(name='bench',model='shoe_worktop',at=[0,0,0])],
    views=[dict(eye=(.11,-.87,.90),target=(.023,0,.055),fov=42),
           dict(eye=(-.59,-.63,.45),target=(0,0,.067),fov=54)])


def success(r):
    occupied=set()
    for n in rails:
        a,p=r.frame(n)
        tips=p+.175*np.array([[-1],[1]])*a[:,0]
        w=r.local(tips,'west')*1000
        i=w[:,0].argmin()
        near=w[i]
        far=r.local(tips[1-i],'east')*1000
        y=min(slots,key=lambda s:abs(near[1]-s))
        if (abs(near-[-16,y,106])<[1.6,.8,.8]).all() and (abs(far-[-16,-y,106])<[1.6,.8,.8]).all():
            occupied.add(y)
    def standing(n):
        A,p=r.frame(n)
        return r.tilt(n)<2 and abs(p[2])+.133*abs(A[2,1])<.0015
    names=['west','east',*rails]
    return dict(home=len(occupied)==4,standing=standing('east') and standing('west'),
                parallel=r.frame('west')[0][:,0]@r.frame('east')[0][:,0]<-.9995,
                still=max(r.speed(n) for n in names)<.02,clear=r.released(*names,clearance=.01))
