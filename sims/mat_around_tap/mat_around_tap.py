"""Source: https://huggingface.co/datasets/PerceptronAI/EgoHome/resolve/main/data/test/5f7119776636_001.mp4 | 53–60 s | Licence: CC BY-NC 4.0

PerceptronAI EgoHome 5f7119776636_001 53–60 s, CC BY-NC 4.0.
The filmed operator first lays down the right wing. Start at the left-hand
straightening step (about 55 s), with the slit open and the wing over the bowl.
390 x 120 mm estimated against two bowls and a presumed 40 mm faucet.
STAND-IN: uniform 3 mm rubber instead of ribs, estimated modulus 1.1 MPa,
8 mm sloping lip around a 44 mm opening. Water off.
"""
import numpy as np
from engine.strands import gasket


def splash():
    # Square perimeter in clockwise order from the rear slit, and four
    # rings expanding from the collar to this square. Extend the wings.
    half=.060
    right=[(.003,.060)]+[(i*.012,.06) for i in range(1,6)]+[(.06,.06-i*.012) for i in range(1,11)]+[(.06-i*.012,-.06) for i in range(1,6)]
    edge=np.array(right+[(-x,y) for x,y in right[-2::-1]])
    unit=edge/np.linalg.norm(edge,axis=1)[:,None]
    n=len(edge)
    hole=unit*.030
    hole[[0,-1],0]=[.002,-.002]
    p=[(1-t)*hole+t*edge for t in np.linspace(0,1,5)]
    v=list(np.vstack(p))
    f=[]
    for j in range(4):
        for i in range(n-1):
            k=j*n+i
            f.extend([(k,k+1,k+n+1),(k,k+n+1,k+n)])
    for sign in (-1,1):
        ids=np.flatnonzero(abs(edge[:,0]-sign*half)<1e-8)+4*n
        for j in range(1,12):
            new=np.arange(len(ids))+len(v)
            v.extend([np.asarray(v[k])+[sign*.0123,0] for k in ids])
            for i,k in enumerate(ids[:-1]):
                f.extend([(k,ids[i+1],new[i+1]),(k,new[i+1],new[i])])
            ids=new
    # Upturned collar. Preserve both sides of the slit.
    v=[[*a,0.] for a in v]
    inner=0
    for z in (.004,.008):
        nxt=len(v)
        v.extend([[x,y,z] for x,y in (hole*(.030-z)/.030)])
        for i in range(n-1):
            f.extend([(nxt+i,nxt+i+1,inner+i+1),(nxt+i,inner+i+1,inner+i)])
        inner=nxt
    v=np.asarray(v);f=np.array(f)
    assert len(np.unique(f))==len(v) and len(np.unique(np.sort(f,1),axis=0))==len(f)
    a=gasket('mat',[0,0,0],.022,.060,.003,1.1e6,1120,.86,colour=(.58,.57,.60))
    a['net']=(v,f)
    # The right wing is laid down first. At 55 s the left is still
    # pointing towards the bowl, with the slit open around the stem.
    x,y,z=v.T
    angle=np.radians(17)*np.clip(.5-x/.060,0,1)
    u=x*np.cos(angle)-(y+.040)*np.sin(angle)
    w=x*np.sin(angle)+(y+.040)*np.cos(angle)-.040
    dist=np.hypot(u,w)
    scale=np.maximum(1,.023/dist)
    a['start']=np.column_stack([u*scale,w*scale,z+.00165])
    return a


mat=splash()
# After 1 s settling on the counter from the pose above.
mat['start']=np.load(__file__[:-3]+'.npz')['start']
scene=dict(task='mat_around_tap',title='Fit the grey mat around the kitchen tap so the slit closes behind the post and both wings lie flat along the counter. Let go.',
           floor=-.88,exposure=.9,objects=[
               dict(name='sink',model='tap_sink',at=[0,0,0]),
               dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-.88])],
           sheets=[mat], views=[dict(eye=(.45,-.6,.53),target=(0,-.08,.09),fov=48),
                                dict(eye=(-.34,-.42,.31),target=(0,-.04,.04),fov=47)])


def success(r):
    c=r.sheet('mat')
    q=c.p
    hole=q[-41:]
    gap=np.linalg.norm(hole[0]-hole[-1])
    return dict(around=np.linalg.norm(hole[:,:2].mean(0))<.007 and gap<.012 and np.linalg.norm(q[164]-q[204])<.014,
                flat=np.quantile(abs(q[:-82,2]-.0015),.95)<.006 and np.max(abs(q[:,2]))<.018,
                on_counter=q[:,1].min()>-.081, free=c.let_go(), still=c.still()<.006,
                rear_mm=1000*np.linalg.norm(q[164]-q[204]), gap_mm=1000*gap, centre_mm=1000*np.linalg.norm(hole[:,:2].mean(0)))
