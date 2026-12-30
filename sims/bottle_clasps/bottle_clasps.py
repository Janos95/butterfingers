"""Source: https://huggingface.co/datasets/rhos-ai/gm100-cobotmagic-lerobot/resolve/main/task_00057/videos/chunk-000/observation.images.camera_top/episode_000000.mp4 | 36–117 s | Licence: MIT

GM-100 Cobot Magic task 00057 episode 0, 36–117 s, MIT. Own path.
Dry bottle. Hidden catches, dimensions and hinge resistance estimated.
"""
import numpy as np

scene=dict(title='Turn the blue lid picture up and close the bottle with all four clasps hooked under the rim. Stand it on the white tray and let go.',
           hands=2,task='km11_2',head=[0,-.48,.62],exposure=.66,
           objects=[dict(name='bottle',model='four_beaker',mass=.128,friction=.58,at=[0,.04,0]),
                    dict(name='lid',model='four_blue',mass=.035,friction=.62,at=[0,-.145,.0167],quat=[0,1,0,0]),
                    dict(name='tray',model='four_tray',mass=.14,friction=.52,at=[.181,.04,0]),
                    dict(name='table',model='table',at=[0,-.15,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.035,-.11,.83),target=(.028,-.02,.102),fov=47),
                  dict(eye=(-.34,-.29,.263),target=(0,.02,.129),fov=43)])


def success(r):
    a,p=r.frame('bottle')
    b,q=r.frame('lid')
    c,t=r.frame('tray')
    d=a.T@(q-p)
    u=c.T@(p-t)
    checks=dict(seated=np.linalg.norm(d[:2])<.0025 and abs(d[2]-.145)<.001 and a[:,2]@b[:,2]>.999,
                tray=abs(u[0])<.049 and abs(u[1])<.069 and abs(u[2]-.004)<.001 and a[2,2]>.999)
    for angle in range(45,360,90):
        name='clip'+str(angle)
        h,v=r.frame('lid/'+name)
        x,y=np.cos(np.radians(angle)),np.sin(np.radians(angle))
        # Sample the inside bearing edge in the bottle frame. At least 1 mm
        # of it must actually extend under a ledge, even on a turned lid.
        side=np.linspace(-.0085,.0085,35)
        edge=np.stack([.014*x-side*y,.014*y+side*x,np.full_like(side,-.006)])
        tip=a.T@(v[:,None]-p[:,None]+h@edge)
        u0,v0=np.abs(tip[:2])
        under=((u0+v0)/np.sqrt(2)<.0348)&((u0+v0)/np.sqrt(2)>.029)
        under &= (np.abs(u0-v0)/np.sqrt(2)<.0098)&(tip[2]>.131)&(tip[2]<.1352)
        checks[name]=np.count_nonzero(under)>=3
    return dict(**checks,free=r.released('bottle','lid',clearance=.010))
