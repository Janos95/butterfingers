"""Source: https://commons.wikimedia.org/wiki/File:Square_knot_suture_technique_with_two_hands.webm | 6–48 s | Licence: CC BY 3.0

Two-hand square knot, Arif Alper Çevik, 6–48 s, CC BY 3.0.
Own trajectory. Fixed board bands and enlarged taped end grips.
"""
import numpy as np

def turn(s):
    # The first loose throw around the bands, as both hands start to pull.
    a=np.linspace(0,3*np.pi,25)
    return [[s*x,.006*np.cos(phi),.022+s*.006*np.sin(phi)] for x,phi in zip(np.linspace(-.026,.026,len(a)),a)]+[
        [.061*s,-.016,.016],[.077*s,-.048,.013],[.079*s,-.069,.004],
        *([ [.081,-.125,.012],[.064,-.165,.016],[.042,-.187,.012],[.012,-.18,.004],[-.004,-.147,.0036],[-.008,-.095,.004]] if s==1 else
          [[-.078,-.130,.0035],[-.058,-.154,.0035],[0,-.154,.016],[.038,-.154,.0035],[.14,-.154,.004]])]

scene=dict(title='Finish the square knot on the practice board. Tuck the loose end through the second throw, pull both ends tight and let go.',
           hands=2,task='self_two_8',head=[0,-.48,.72],exposure=.55,
           objects=[dict(name='board',model='reef_board',at=[0,0,0]),
                    *[dict(name=name,model=('reef_tip',dict(white=s==1)),at=[-.008,-.074,0] if s==1 else [.162,-.154,0],mass=.006,friction=.78)
                      for name,s in [('cream',1),('purple',-1)]],
                    dict(name='table',model='table',at=[0,-.12,0]),dict(name='room',model='room',at=[0,0,0])],
           cables=[dict(name=name+'Line',radius=.0032,density=.017,EI=2.8e-7,friction=.64,step=.0076,
                        rgb=(.98,.87,.72) if s==1 else (.67,.46,.86),clear=0,
                        start=dict(to='world',at=[-.036*s,.009,.0154],dir=[0,0,1]),
                        points=turn(s),
                        end=dict(to=name,at=[0,-.01,.006] if s==1 else [-.01,0,.006],dir=[0,-1,0] if s==1 else [-1,0,0]))
                   for name,s in [('cream',1),('purple',-1)]],
           views=[dict(eye=(.015,-.34,.88),target=(0,0,.074),fov=53),
                  dict(eye=(.09,-.17,.28),target=(0,0,.04),fov=49)])


def square(lines, tilt):
    # Project the actual centre lines along a slightly oblique view. A square
    # knot has two opposed throws. Each cord meets the other's three crossings
    # of a throw in reverse order. A granny knot continues alternating instead.
    a,b=lines
    p,q=[x[:,:2]+x[:,2:]*tilt for x in lines]
    u,v=np.diff(p,axis=0)[:,None],np.diff(q,axis=0)[None,:]
    delta=q[None,:-1]-p[:-1,None]
    def cross(x,y):
        return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    det=cross(u,v)
    with np.errstate(invalid='ignore',divide='ignore'):
        t,w=cross(delta,v)/det,cross(delta,u)/det
    i,j=np.where((t>=0)&(w>=0)&(t<1)&(w<1))
    if len(i)!=6:
        return False
    f,g=t[i,j],w[i,j]
    k=np.argsort(i+f)
    if not np.array_equal(np.argsort((j+g)[k]),[2,1,0,5,4,3]):
        return False
    top=a[i]+f[:,None]*(a[i+1]-a[i])
    bottom=b[j]+g[:,None]*(b[j+1]-b[j])
    sign=np.array([1,-1,1,1,-1,1])
    dz=(top[:,2]-bottom[:,2])[k]
    if not (np.all(dz*sign>.003) or np.all(dz*sign<-.003)):
        return False
    # Require both turns drawn together, including the arcs between crossings.
    core=np.vstack([a[i.min():i.max()+2],b[j.min():j.max()+2]])
    return np.linalg.norm(core-core.mean(0),axis=1).max()<.030 and np.max(abs(dz))<.020


def success(r):
    lines=np.split(r.nodes[-1,:,:3],r.e.cable['first'][1:-1])
    views=[(0,0),(.35,.18),(-.35,-.18),(.16,-.42),(-.16,.42),(.6,-.4),(-.6,.4)]
    return dict(square=sum(square(lines,t) for t in views)>=2,
                free=r.released('cream','purple',clearance=.010))
