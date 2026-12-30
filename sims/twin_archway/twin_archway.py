"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 0–211 s | Licence: Apache-2.0

ABC-130k val 30 (Apache-2.0), 0–211 s up through the second
walnut plank, before the roof. Right wrist at 35 s, sleepers 65 x 22 px,
at 73 s arch ~65 x 33 px with half-span opening. Assume 24 mm unit,
heights estimated. Parts staged upright around the construction area.
"""
import numpy as np
from engine.materials import loose

parts=[('near','beam',-73,115,.027),('far','beam',73,115,.027),
       ('left','arch',-142,19,.0145),('right','arch',142,19,.0145),
       ('sill','lintel',-54,-129,.010),
       ('pier1','column',-144,-91,.012),('pier2','column',144,-91,.012),
       ('cap','lintel',54,-129,.010)]
scene=dict(task='twin_archway',exposure=.46,physics=dict(iterations=18,relax=8),
    title=('Build a double archway. The two long beams lie flush side by side, with the two arches flush side by side across them, openings in line and all four feet fully supported. '
           'One dark plank lies centered across both arches. The two round posts stand side by side on it, one over each arch, with the other dark plank squarely across both tops and its edges lined up with the first plank. '
           'Leave both posts fully between the planks and the structure standing free.'),
    objects=[dict(name=n,model='arcade_'+m,at=[x*.001,y*.001,0],**loose('wood',mass))
             for n,m,x,y,mass in parts]+[dict(name='bench',model='arcade_table',at=[0,0,0])],
    views=[dict(eye=(.36,.335,.405),target=(0,0,.043),fov=47),
           dict(eye=(-.49,.16,.31),target=(0,0,.043),fov=51)])


def success(r):
    def on(n,base,x=0,y=0,z=0):
        A,p=r.frame(n)
        q=np.array([[i*x,j*y,z] for i in (-1,1) for j in (-1,1)])
        return r.local(p+.001*q@A.T,base)*1000

    def pair(a,b,base,axis):
        return sorted((a,b),key=lambda n:on(n,base)[0,axis])

    def aligned(a,b,axis,span):
        corners=on(b,a,*span)
        return (np.ptp(corners[:,axis])<2*span[axis]+3 and
                abs(corners[:,axis^1]).max()<span[axis^1]+3 and
                abs(corners[:,axis].min()-span[axis])<3 and abs(corners[:,2]).max()<1.6)

    low,high=pair('near','far','near',1)
    left,right=pair('left','right',low,0)
    feet=True
    for arch in (left,right):
        for side,beam in ((-1,low),(1,high)):
            # Select each foot in the supporting beam's frame, allowing either arch end first.
            corners=on(arch,low,11.8,23.8)
            end=on(arch,beam,11.8,23.8)[np.argsort(side*corners[:,1])[-2:]]
            inner=on(arch,beam,11.8,12.2)[np.argsort(side*corners[:,1])[-2:]]
            foot=np.vstack((end,inner))
            feet &= bool((abs(foot)<[38.5,14.5,26]).all() and abs(foot[:,2]-24).max()<1.6)
    bottom,top=sorted(('sill','cap'),key=lambda n:r.frame(n)[1][2])
    a=on(bottom,low,25,12)
    sill=(abs(a[:,0]).max()<29 and abs(a[:,1]-12).max()<15.5
          and all(abs(on(bottom,n)[:,2]-24).max()<1.6 for n in (left,right)))
    posts=True
    for n in ('pier1','pier2'):
        for base,z,height in [(bottom,0,13),(top,44,0)]:
            x,y,h=on(n,base,z=z)[0]
            posts &= bool(abs(x)<16 and abs(y)<3 and abs(h-height)<1.6)
    cap=on(top,bottom,25,12)
    names=[p[0] for p in parts]
    return dict(beams=aligned(low,high,1,(36,12)) and abs(r.frame(low)[1][2])<.002,
                arches=aligned(left,right,0,(12,24)) and feet,
                sill=sill,posts=posts,cap=abs(cap[:,0]).max()<29 and abs(cap[:,1]).max()<15.5,
                upright=max(r.tilt(n) for n in names)<4,still=max(r.speed(n) for n in names)<.02,
                clear=r.released(*names,hands=('hand',),clearance=.01))
