"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 48–121 s | Licence: CC BY 4.0

HomER v2, toloka/homer-v2 id 351, 48–121 s, CC BY 4.0.
Own path. Estimated 144 mm diameter, 50 mm shoulders and hidden latch profiles
from the hands. The carrying handles start raised. No food or kitchen clutter.
"""
import numpy as np

scene=dict(title='Put the pink lunch carrier together with all three tiers, the white insert and the pink lid. Both white bars must hold under the bottom tier with their clasps shut and the handles folded flat. Leave it standing on the table.',
           hands=2,head=[0,-.7,.74],task='km7_4',
           objects=[dict(name='base',model=('lunch_tier',dict(base=True)),mass=.112,at=[0,0,0],friction=.55),
                    dict(name='middle',model='lunch_tier',mass=.084,at=[-.12,.162,.005],friction=.53),
                    dict(name='upper',model='lunch_tier',mass=.084,at=[.138,.207,.005],friction=.53),
                    dict(name='insert',model='lunch_insert',mass=.037,at=[0,.328,.005],friction=.53),
                    dict(name='cover',model='lunch_top',mass=.079,at=[0,-.202,.153965],friction=.48),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.34,-.77,.73),target=(0,.028,.105),fov=50),
                  dict(eye=(-.46,-.39,.26),target=(0,0,.106),fov=42)])


def success(r):
    a,p=r.frame('base')
    ok=dict(standing=a[2,2]>.999 and abs(p[2])<.002)
    # Each spigot fits the rim immediately below it. Clearances can add up across the stack.
    lower,centre=a,p
    for part,height in [('middle',.05),('upper',.05),('insert',.05),('cover',.012)]:
        b,q=r.frame(part)
        d=lower.T@(q-centre)
        ok[part]=np.linalg.norm(d[:2])<.0023 and abs(d[2]-height)<.0006 and b[:,2]@lower[:,2]>.99995
        lower,centre=b,q
    for s,name in [(-1,'west'),(1,'east')]:
        b,q=r.frame('cover/'+name+'Bar')
        lip=a.T@(q+b@[-s*.009,0,-.161]-p)
        ok[name]=.061<np.linalg.norm(lip[:2])<.070 and .015<lip[2]<.0181 and r.angle('cover/'+name)<0
    return dict(**ok,flat=min(r.angle('cover/'+x) for x in ['front','back'])>82,
                free=r.released('base','middle','upper','insert','cover'))
