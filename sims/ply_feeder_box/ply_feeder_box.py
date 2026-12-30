"""Source: https://archive.org/details/The_Ben_Heck_Show_79 | 318–343 s | Licence: CC BY-NC-SA 3.0

The Ben Heck Show 79, 318–343 s, CC BY-NC-SA 3.0, Internet Archive.
At 4 Hz from 316 s, 1280x720, #14 shows five bottom holes ~24 px
long at 40 px pitch, sheet edge ~11 px. #37 base tabs go into
the wall, six teeth above it. #100 shows two decks with the teeth
passing through them. Assume the stated 6 mm ply, 10 mm teeth at
20 mm pitch and .15 mm laser clearance per side. Top pickup cut
away, stack inferred. No glue, motor or wires. Starting wall racks
and a plinth stand in for support by the builder's hands.
"""
import numpy as np
from engine.materials import loose


def ply(n,m,x,y,z,w):
    return dict(name=n,model='feed_'+m,at=[x*.001,y*.001,(z+.02)*.001],**loose('wood',w))


scene=dict(task='ply_feeder_box',hands=2,exposure=.53,head=[0,-.59,.56],
           title='Assemble the plywood dispenser. Fit both side walls to the base, with the curved cutouts toward the bowl ring. Seat both slotted decks flat on the walls, the one with extra small holes on top. All the teeth should be through their slots. Let go of the box.',
           objects=[ply('base','base',0,0,15,.079),ply('right','wall',161,0,0,.058),
                    ply('left','wall',-161,0,0,.058),ply('deck','deck',-113,-165,0,.061),
                    ply('cover','cover',113,-165,0,.060),dict(name='table',model='feed_table',at=[0,0,0])],
           views=[dict(eye=(.028,-.59,.57),target=(0,-.032,.068),fov=45)])


def success(r):
    def point(n,x,y,z):
        A,p=r.frame(n)
        return A@np.array([x,y,z])+p*1000
    fits={}
    for sign,n in [(1,'right'),(-1,'left')]:
        bottom=max(np.linalg.norm(point(n,x,y,18)-point('base',67*sign+x,y,3))
                   for y in range(-40,41,20) for x in [-3,3])
        fits[n]=bottom<.48
        fits[n+'_mm']=bottom
        for deck,z in [('deck',119),('cover',125)]:
            err=max(np.linalg.norm(point(n,0,y,z+h)-point(deck,67*sign,y,h))
                    for y in range(-50,51,20) for h in [0,6])
            fits[n+'_'+deck]=err<.57
            fits[n+'_'+deck+'_mm']=err
    names=['right','left','base','deck','cover']
    return dict(**fits,upright=r.tilt('base')<2,released=r.released(*names,clearance=.010),
                still=max(np.linalg.norm(np.ptp(r.track(n)[-50:],axis=0)) for n in names)<.0005)
