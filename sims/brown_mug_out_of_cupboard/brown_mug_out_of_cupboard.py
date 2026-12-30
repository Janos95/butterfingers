"""Source: https://hd-epic.github.io/ (dataset) | 1291.55–1294.1 s | Licence: CC BY-NC 4.0

ROUGH HD-EPIC P01-20240204-142301, CC BY-NC 4.0 non-commercial.
1291.55–1294.1 s. The mug emerges from behind two front cups.
Estimate from lower shelf in 1291.8 and mug in 1293.2. Assume 80 mm
front rim (~62 px), 100–110 mm high, 247 mm to glass. Dark glass ~48 px.
STAND-IN: hidden handle angles, mug diameters, masses, rear spacing,
door held open and glasses above fixed. Ends before closing the door.
"""
import numpy as np
from engine.materials import loose

navy=(.15,.17,.21)
cream=(.96,.77,.53)
cups=[
 ('brown',0,157,90,31,87,(.35,.185,.103)),
 ('cream',-54,48,-42,40,107,cream),
 ('white',49,49,43,38,95,(.93,.92,.89)),
 ('grey',152,55,72,39,101,navy),
 ('black',-171,46,-35,37,104,(.075,.066,.075)),
 ('blue',-105,163,90,38,99,(.11,.28,.54)),
 ('red',100,157,123,36,100,(.67,.17,.14))]


def mug(n,x,y,a,r,h,c):
    smoke=n=='brown'
    return dict(name=n,model=('inverted_mug',dict(r=r,h=h,rgb=c,smoke=smoke)),
                at=[x*.001,y*.001,.0001],yaw=a,**loose('glass' if smoke else 'glaze',.169 if smoke else .285))


scene=dict(task='brown_mug_out_of_cupboard',title='Take the small brown glass mug from behind the front row and hold it completely outside the cupboard. Keep all the other cups and the bottle standing on the shelf.',
           start_over='path first',exposure=.94,floor=-1.42,objects=[
               *[mug(*a) for a in cups],
               dict(name='bottle',model='blue_flask',at=[.178,.222,.0001],**loose('plastic',.26)),
               dict(name='cabinet',model='high_cabinet',at=[0,0,0]),
               dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-1.42])],
           views=[dict(eye=(.075,-.56,.235),target=(0,.083,.11),fov=44),
                  dict(eye=(-.115,-.39,.215),target=(0,.11,.09),fov=54)])


def success(r):
    def standing(n):
        x,y,z=r.frame(n)[1]
        return -.301<x<.257 and 0<y<.302 and abs(z)<.004 and r.tilt(n)<5 and r.speed(n)<.015
    return dict(out=r.points('brown')[:,1].max()<-.002,
                held=np.linalg.norm(r.points('brown','hand'),axis=1).min()<.042 and r.frame('brown')[1][2]>-.35,
                steady=r.speed('brown')<.015,others=all(standing(n) for n,*_ in cups[1:]) and standing('bottle'))
