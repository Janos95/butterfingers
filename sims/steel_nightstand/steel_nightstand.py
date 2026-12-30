"""Source: https://holoassist.github.io/ (dataset) | 223–303 s | Licence: CDLA-Permissive-2.0

HoloAssist z009-june-15-22-knarrevik_assemble, 223–303 s, CDLA-Permissive-2.0.
Own hand starts on four M6 screws. Estimated flange widths and nut positions.
Three legs already bolted to the shelf. Loose screws presented upright in cups.
Round white table, drawer unit, tape mark and key from the video. The carton,
folded instructions, room layout and light placement are estimates.
"""
import numpy as np

holes=[(-.076,-.128),(-.028,-.128),(.158,-.128),(.158,.128)]
cups=[(.006,-.225),(.082,-.225),(.196,-.225),(.196,.225)]


def nuts(x,y,u,v,z=.3678):
    return dict(internal=True,down=True,xy=(x,y),grid=(u,v),z=z,height=.007,d=.006,pitch=.001,play=.00019)

scene=dict(title='Finish the steel table on its side. Fit the fourth leg to the shelf and the top tray over all four legs. Start both shelf screws and both upper tray screws at least two turns each. Let go.',
           hands=2,exposure=.85,task='km8_3',holding=.024,head=[0,-.76,.88],metric_contacts=True,
           objects=[dict(name='frame',model='nightstand_frame',at=[0,0,0],mass=1.65,friction=.5),
                    dict(name='leg',model='nightstand_leg',at=[.012,0,-.0002],mass=.149,friction=.62),
                    dict(name='tray',model='nightstand_tray',at=[.117,0,0],mass=.43,friction=.56),
                    *[dict(name='screw'+str(i),model='nightstand_screw',at=[x,y,.368],quat=[1.,0,0,0],
                           thread_mu=.14,mass=.006,roll=1e-9,friction=.72) for i,(x,y) in enumerate(cups)],
                    *[dict(name='cup'+str(i),model='nightstand_holder',at=[x,y,0]) for i,(x,y) in enumerate(cups)],
                    dict(name='table',model='nightstand_table',at=[0,0,0]),
                    dict(name='room',model='nightstand_room',at=[0,0,0])],
           views=[dict(eye=(.42,-.86,.98),target=(0,-.02,.218),fov=51),dict(eye=(-.41,-.54,.71),target=(.008,0,.312),fov=47)])


def success(r):
    a,p=r.frame('frame')
    ok={}
    for part in ('leg','tray'):
        b,q=r.frame(part)
        ok[part]=np.linalg.norm(q-p)<.003 and np.trace(a.T@b)>2.9999
    screws=['screw'+str(j) for j in range(4)]
    poses=[r.frame(name) for name in screws]
    for i,(x,y) in enumerate(holes):
        c,t=r.frame('frame' if i<2 else 'tray')
        # Interchangeable screws. The tip must be at least two pitches into this bore.
        def started(b,q):
            u=c.T@(q-t)-[x,y,.3678 if i<2 else .3663]
            return np.linalg.norm(u[:2])<.00045 and .00195<u[2]<.00705 and b[:,2]@c[:,2]<-.999
        ok['hole'+str(i)]=any(started(b,q) for b,q in poses)
    return dict(**ok,free=r.released('frame','leg','tray',*screws))
