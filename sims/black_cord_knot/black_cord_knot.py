"""Source: https://huggingface.co/datasets/sfetzel/STUBA-RopeKnot (dataset) | 0–29.5 s | Licence: Apache-2.0

sfetzel/STUBA-RopeKnot episode 2, Apache-2.0, 0–29.5 s.
SO-101 film, table-plane trace estimated from the overhead view.
4 mm hollow braid and 1 mm wall, 8 g/m and EI 1.5 µN m² estimated.
Clamp fixed at the first station. Franka path.
"""
from engine.strands import braid
import numpy as np

trace = [(62,77),(100,84),(121,90),(149,104),(163,109),(169,109),
         (173,104),(177,94),(182,76),(189,57)]


def cord():
    points=np.array([[.002*(u-32)-.17,.0027*(72-v),.00202] for u,v in [(32,72),*trace]])
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    t=np.linspace(0,d[-1],int(np.ceil(d[-1]/.003))+1)
    x=np.stack([np.interp(t,d,q) for q in points.T],axis=1)
    axial=2*1.5e-6/(.0015**2*.009)
    m=dict(weight=.008/.009, along=axial, across=axial, both=0.,
           shear=axial/3, lock=0., bend=(axial*.001**2/12,)*2,
           poisson=0., slow=0., bends=0., stuck=0., rub=(0.,0.,0.),
           grow=0., fold=0., half=.0005, core=.001/6, firm=2e4,
           side=1e8, mu=.6, crease=0.)
    return braid('cord',x,[0,0,1],d[-1],.004,m,sides=6,sewn=[0],colour=(.052,.048,.046))


scene = dict(
    title='Tie a single overhand knot in the black cord, pull it tight and let go.',
    task='black_cord_knot', exposure=.52,
    objects=[dict(name='clamp',model='cord_clamp',at=[-.17,0,0]),
             dict(name='bench',model='wire_bench',at=[0,0,0])],
    sheets=[cord()],start_over='path first',
    views=[dict(eye=(.05,-.39,.49),target=(0,-.03,0),fov=47),dict(wrist=1)])


def trefoil(p, tilt):
    """Read the open strand along its length. Remove simple curls. The
    shortest overhand diagram visits ABCABC, alternately over and under.
    Require a compact crossing cluster, with both ends outside it.
    """
    xy = p[:,:2] + p[:,2:] * tilt
    d = np.diff(xy,axis=0)
    i,j = np.triu_indices(len(d),2)
    def cross(a,b):
        return a[:,0]*b[:,1]-a[:,1]*b[:,0]
    det = cross(d[i],d[j])
    delta = xy[j]-xy[i]
    with np.errstate(divide='ignore',invalid='ignore'):
        t,u = cross(delta,d[j])/det, cross(delta,d[i])/det
    visits = []
    for k in np.flatnonzero((t>=0)&(t<1)&(u>=0)&(u<1)):
        a,b = i[k],j[k]
        x = p[a]+t[k]*(p[a+1]-p[a])
        y = p[b]+u[k]*(p[b+1]-p[b])
        visits.extend([(a+t[k],k,x[2]>y[2],x),(b+u[k],k,x[2]<y[2],y)])
    visits.sort(key=lambda v:v[0])
    while True:
        for k in range(len(visits)-1):
            if visits[k][1] == visits[k+1][1]:
                del visits[k:k+2]
                break
        else:
            break
    if len(visits)!=6:
        return False
    _,labels,over,xyz = zip(*visits)
    if labels[:3]!=labels[3:] or any(a==b for a,b in zip(over,over[1:])):
        return False
    center = np.mean(xyz,axis=0)
    core = p[int(visits[0][0]):int(visits[-1][0])+2]
    return (np.linalg.norm(core-center,axis=1).max()<.014 and
            np.linalg.norm(p[[0,-1]]-center,axis=1).min()>.016)


def success(r):
    p = r.sheet('cord').p.reshape(-1,6,3).mean(1)
    # The palm can be close while both pads are clear.
    local = r.local(p,'hand')
    gap = r.states[-1, r.index('hand'), 13]
    # Distance to the nearer pad face, allowing 2 mm for the cord radius.
    offset = np.abs(local)
    offset[:,0] -= gap/2
    offset[:,1:] = np.maximum(0, offset[:,1:] - [.0105,.009])
    clear = np.linalg.norm(offset,axis=1).min()>.012
    return dict(tight_overhand=sum(trefoil(p,t) for t in
                [(0,0),(.21,.13),(-.25,.12),(.12,-.27),(-.11,-.22)])>=2,
                released=clear)
