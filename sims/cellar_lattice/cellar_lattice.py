"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 0–148.57 s | Licence: Apache-2.0

ABC-130k val #107, 0-148.57 s, Apache-2.0, top file 004 from 1819.03.
750 ml label at 80 s. Assume 74 x 296 mm. Native 224 px wrist images:
about 60 px across at 130 s alongside 9 px lattice bars, neck ~23 px.
Wooden rails 12 mm wide, 132 mm apart, 86 mm clear between parallel
bars, estimated. Empty lightweight bottles; fixed scissor angles on a
loose rack raised on a 58 mm butcher block for wrist clearance. Common body profile stands in for differing shoulders.
"""
import numpy as np
from engine.materials import loose

places=[(0,0),(-138,0),(138,0),(-69,1),(69,1),(0,2)]
starts=[(270,-50),(-266,-99),(270,52),(-266,3),(270,154),(-266,105)]
bottles=['bottle'+str(i) for i in range(6)]
scene=dict(task='cellar_lattice',exposure=.49,
    title=('Lay all six bottles in the wooden wine rack with their necks pointing out the same side, three across the bottom, two in the middle and one on top. '
           'Each bottle must rest level with its wide body seated on both the front and rear supports. Leave the rack upright and let go.'),
    objects=[dict(name='rack',model='cellar_lattice',at=[0,.231,.058],**loose('wood',.51)),
             *[dict(name=n,model='cellar_'+m,at=[x*.001,y*.001,0],**loose('glass',.3))
               for n,m,(x,y) in zip(bottles,['moss','olive','olive','clear','clear','olive'],starts)],
             dict(name='bench',model='cellar_bench',at=[0,0,0])],
    views=[dict(eye=(-.75,-.49,.64),target=(0,.096,.142),fov=51),
           dict(eye=(-.76,.37,.45),target=(0,.1,.142),fov=55)])


def success(r):
    occupied=set()
    for n in bottles:
        M,p=r.frame(n)
        start,end=r.local(np.array([p,p+M[:,2]*.17]),'rack')*1000
        axis=(end-start)/170
        if abs(axis[1])<.99: continue
        reach=(np.array([-66,66])-start[1])/axis[1]
        if reach.min()<0 or reach.max()>174: continue
        centres=start+reach[:,None]*axis
        for x,j in places:
            if np.max(abs(centres[:,0]-x))<5 and np.max(abs(centres[:,2]-69.5-69*j))<4:
                occupied.add((x,j,np.sign(axis[1])))
    return dict(seated=any(all((x,j,s) in occupied for x,j in places) for s in [-1,1]),
                upright=r.tilt('rack')<4,still=max(r.speed(n) for n in ['rack',*bottles])<.02,
                clear=r.released('rack',*bottles,hands=('hand',),clearance=.025))
