"""Source: https://huggingface.co/datasets/rhos-ai/gm100-cobotmagic-lerobot (dataset) | 3–59 s | Licence: MIT

GM-100 Cobot Magic, rhos-ai/gm100-cobotmagic-lerobot task 00069 ep 0, 3–59 s, MIT.
Own path. Top tie fixed to the worktop, knots approximated as rigid. Extend
the sequence seen in the film by one crossing. Cord size and stiffness estimated.
"""
import numpy as np

tips=['tail0','tail1','tail2']
ends=[(.16*s,.175-np.sqrt(.370**2-(.152*s)**2)) for s in (-1,0,1)]
scene=dict(title='Plait the three black cords into a single braid with at least six crossings. At each crossing an outer cord goes over the middle one, alternating sides. Leave the braid on the table and let go.',
           task='km11_4',hands=2,head=[0,-.39,.67],exposure=.52,
           objects=[dict(name='tie',model='plait_tie',at=[0,.19,0]),
                    *[dict(name=name,model='plait_end',at=[x,y,0],mass=.003,friction=.73)
                      for name,(x,y) in zip(tips,ends)],
                    dict(name='table',model='table',at=[0,-.12,0]),dict(name='room',model='room',at=[0,0,0])],
           cables=[dict(name='cord'+str(i),radius=.003,density=.016,EI=4e-7,friction=.68,step=.0078,
                        rgb=(.12,.12,.125),clear=0,start=dict(to='world',at=[(i-1)*.008,.184,.00305],dir=[0,-1,0]),
                        points=[[x/2+(i-1)*.004,(y+.193)/2,.00305],[x,y+.024,.00305]],
                        end=dict(to=name,at=[0,.009,.004],dir=[0,1,0]))
                   for i,(name,(x,y)) in enumerate(zip(tips,ends))],
           views=[dict(eye=(.015,-.28,.75),target=(0,0,0),fov=46),
                  dict(eye=(-.15,.27,.46),target=(0,.107,0),fov=38)])


def crossings(lines):
    # Project onto the table. Keep track of which way along each strand we met a crossing.
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    events=[]
    for i,j in ((0,1),(0,2),(1,2)):
        a,b=lines[i][:-1,None],lines[j][None,:-1]
        u,v=np.diff(lines[i],axis=0)[:,None],np.diff(lines[j],axis=0)[None]
        det=cross(u,v)
        with np.errstate(divide='ignore',invalid='ignore'):
            t,w=cross(b-a,v)/det,cross(b-a,u)/det
        for k,l in zip(*np.where((t>=0)&(t<1)&(w>=0)&(w<1))):
            x=a[k,0]+t[k,l]*u[k,0]
            y=b[0,l]+w[k,l]*v[0,l]
            events.append(({i:k+t[k,l],j:l+w[k,l]},i if x[2]>y[2] else j,abs(x[2]-y[2])))
    return events


def count(lines):
    events=crossings(lines)
    order=[0,1,2]
    side=None
    total=len(events)
    for _ in range(total):
        # Two crossings share at least one strand. Take the next one on both its strands.
        e=next((e for e in events if all(other[0].get(i,np.inf)>=s for i,s in e[0].items() for other in events)),None)
        if e is None:
            return 0
        pair,over,depth=e
        k=order.index(over)
        if k==1 or k==side or order[1] not in pair or depth<.004:
            return 0
        side=k
        order[k],order[1]=order[1],order[k]
        events.remove(e)
    return total


def success(r):
    lines=np.split(r.nodes[-1,:,:3],r.e.cable['first'][1:-1])
    n=count(lines)
    return dict(plait=n>=6,crossings=n,down=max(r.frame(h)[1][2] for h in tips)<.008,
                free=r.released(*tips))
