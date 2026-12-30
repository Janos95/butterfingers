"""Source: https://www.youtube.com/watch?v=raO6iJY_z-s | 82.4–88.9 s | Licence: CC BY

Creative Commons Attribution, https://www.youtube.com/watch?v=raO6iJY_z-s 82.4–88.9 s.
Own path. Rough stand-in for 40 sheets. Two spring hinges model bending across
the packet. No page slip, longitudinal flex or fanning. Open comb on a fixed base.
"""
import numpy as np

scene=dict(title='Lower the punched stack of paper onto the binding machine so every tooth passes through its hole. Let go.',
           hands=2,holding=.004,head=[0,-.49,.56],task='web3_1',
           objects=[dict(name='binder',model='comb_binder',at=[0,0,0]),
                    dict(name='packet',model='punched_packet',at=[.014,-.05,.231],mass=.067,friction=.54),
                    dict(name='table',model='table',at=[0,-.19,0]),dict(name='room',model='room',at=[0,0,0])],
           views=[dict(eye=(.04,-.58,.68),target=(0,-.068,.18),fov=50),
                  dict(eye=(0,-.13,.515),target=(0,0,.16),fov=54)])


def success(r):
    ok = {}
    for i,name in enumerate(('packet/west','packet','packet/east'),-1):
        rot,p = r.frame(name)
        x = np.arange(i*7-3,i*7+4)*.01428
        holes = p + (x[:,None]-i*.04998)*rot[:,0]
        ok[name.split('/')[-1]] = (np.max(abs(holes[:,0]-x))<.0014 and np.max(abs(holes[:,1]))<.0013
                                   and np.max(abs(holes[:,2]-.142))<.001 and rot[2,2]>.999)
    return dict(**ok,released=r.released('packet'))
