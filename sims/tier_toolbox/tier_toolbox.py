"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 21–105 s | Licence: Apache-2.0

ABC-130k val, episode 994 pack the tool kit, Apache-2.0, 21–105 s.
Right wrist 224 px at 68 s: file grips about 15 px across at 20 px
pitch, 148 px visible file, ratchet head about 30 px. Assume 162 mm file.
Tray lips and vertical clearances inferred. Stand-ins: lift-out tier and
cover instead of linked arms, pliers already under the bottom shelf, first
ratchet in. Flat-sided handles and no working internals or latches.
"""
import numpy as np
from engine.materials import loose

tools=[('green','green',-117,183,-41,26,.104),('black','black',117,183,41,26,.104),
       ('shelf','tray',169,0,0,46,.074),
       *[('file'+str(i),'file',x,-183,-54+20*i,52,.032) for i,x in enumerate([-117,-39,39])],
       *[('driver'+str(i),'driver',x,y,14+20*i,52,.022) for i,(x,y) in enumerate([(-39,183),(39,183),(117,-183)])],
       ('cover','lid',-172,0,0,66,.081)]
scene=dict(task='tier_toolbox',exposure=.47,physics=dict(iterations=10,relax=4),
    title=('Pack the blue toolbox with all three ratchets lying flat above the pliers, the three yellow files together in one half of the upper tray and all three orange screwdrivers in the other. '
           'Every tool must lie flat inside its compartment, with the upper tray and handled lid seated all the way around. Leave the closed box upright and let go.'),
    objects=[dict(name='case',model='toolkit_base',at=[0,0,0],**loose('plastic',.32)),
             dict(name='red',model='toolkit_red',at=[0,0,.026],**loose('plastic',.104)),
             *[dict(name=n,model='toolkit_'+m,at=[x*.001,y*.001,0],**loose('plastic',mass))
               for n,m,x,y,_,_,mass in tools],
             dict(name='bench',model='toolkit_bench',at=[0,0,0])],
    views=[dict(eye=(.63,.31,.84),target=(0,0,.024),fov=42),
           dict(eye=(-.64,.14,.51),target=(0,0,.033),fov=52)])


def success(r):
    def corners(n,base,x,y):
        A,p=r.frame(n)
        return r.local(p+.001*np.array([[i*x,j*y,0] for i,j in ((1,1),(1,-1),(-1,1),(-1,-1))])@A.T,base)*1000

    def seated(n,base,z):
        a=np.abs(corners(n,base,69,90))
        return a[:,0].max()<71 and a[:,1].max()<92 and abs(a[:,2]-z).max()<1.1 and r.tilt(n)<4

    def flat(n,base,z,side=0):
        # The file blade and screwdriver shank are narrower than their handles.
        # Test the actual outline, including the guard, at the divider and rim.
        a=r.points(n,base)*1000
        return (abs(a[:,2].min()-z)<2.6 and abs(a[:,1]).max()<88 and abs(a[:,0]).max()<68
                and (not side or (side*a[:,0]).min()>0) and r.tilt(n)<5)

    def grouped(s):
        return all(flat('file'+str(i),'shelf',6,s) and flat('driver'+str(i),'shelf',6,-s) for i in range(3))

    names=[o['name'] for o in scene['objects'][:-1]]
    return dict(ratchets=all(flat(n,'case',26) for n in ('red','green','black')),
                sorted=grouped(1) or grouped(-1),tray=seated('shelf','case',46),
                closed=seated('cover','shelf',20),upright=r.tilt('case')<4,
                still=max(r.speed(n) for n in names)<.02,clear=r.released(*names,hands=('hand',),clearance=.01))
