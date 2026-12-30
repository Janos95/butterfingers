"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0044/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7971.600,7999.840 | 7971.600–7999.840 s | Licence: CC BY 4.0

HiFi-UMI-2K stand_two_file_boxes_upright_together__0044_530, CC BY 4.0.
Head 1.5 s, wrist 25.5 s. Assume A4 files 246 x 320 mm, 26:130
spine aspect and 3 px clearance. Closed .8 mm PP walls, unknown seams.
The supplied glove recording at .70 m and shift (-.185, -.270, 0)
pushes the green file off the desk. Own Franka path raises each by its
front edge, turns it, sets it down, and pushes it under the shelf.
STAND-IN: solid folds without seams, approximate pad force curve.
"""
import numpy as np


def shell():
    # Refine near the two edges at which fingers tilt the box off the desk.
    x=np.r_[np.linspace(-122.6,-100,4)[:-1],np.linspace(-100,100,7),np.linspace(100,122.6,4)[1:]]
    y=np.r_[np.linspace(-159.6,-128,5)[:-1],np.linspace(-128,159.6,14)]
    axes=[x,y,np.linspace(-31.6,31.6,5)]
    points={}
    faces=[]
    for k in range(3):
        i,j=(k+1)%3,(k+2)%3
        for side in [0,-1]:
            def node(u,v):
                a=[0]*3
                a[k],a[i],a[j]=axes[k][side],axes[i][u],axes[j][v]
                return points.setdefault(tuple(a),len(points))
            for u in range(len(axes[i])-1):
                for v in range(len(axes[j])-1):
                    a,b,c,d=node(u,v),node(u+1,v),node(u+1,v+1),node(u,v+1)
                    if side==0:
                        b,d=d,b
                    faces.extend([(a,b,c),(c,d,a)])
    f=np.array(faces)
    assert len(np.unique(f))==len(points) and len(np.unique(np.sort(f,1),axis=0))==len(f)
    return np.array(list(points))*.001,f


net=shell()
scene=dict(task='hifi4_stand_two_file_boxes_upright_together__0044_530',
           title='Stand the green and pink file boxes on their short ends side by side under the shelf. Let go.',
           objects=[dict(name='desk',model='cubby',at=[0,0,0]),
                    dict(name='lights',model='store_lamps',at=[0,0,0])],
           sheets=[dict(name=n,stuff='polypropylene',thick=.0008,net=net,at=[x,-.115,.03225],colour=c)
                   for n,x,c in [('green',-.215,(.64,.86,.72)),('pink',.099,(.91,.73,.76))]],
           views=[dict(eye=(.32,-.87,.71),target=(-.035,0,.17),fov=57),
                  dict(eye=(-.45,-.66,.40),target=(0,0,.16),fov=65)])


def success(r):
    result={}
    centres=[]
    for name in ('green','pink'):
        c=r.sheet(name)
        p=c.p
        centres.append((p.max(0)+p.min(0))[:2]/2)
        w,d,h=np.ptp(p,axis=0)
        result[name]=(.310<h<.329 and .057<w<.090 and .233<d<.262 and
                      p[:,1].max()>.235 and p[:,1].max()<.280 and
                      p[:,0].min()>-.421 and p[:,0].max()<.271 and
                      p[:,2].max()<.329 and abs(p[:,2].min())<.003 and c.still()<.006 and c.let_go())
    dx,dy=abs(np.subtract(*centres))
    return dict(**result,alongside=.055<dx<.110 and dy<.08)
