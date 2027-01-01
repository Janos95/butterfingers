"""Source: https://hd-epic.github.io/ (dataset) | 1153.37–1155.66 s | Licence: CC BY-NC 4.0

HD-EPIC P01-20240203-135502 1153.37–1155.66 s, CC BY-NC 4.0.
Assume UK 300 mm foil. Width from the end view and fingers, ~34 mm
in a 40 mm carton. STAND-IN: rigid carton with the flap held open,
tight roll without the short loose foil edge. Estimated core and end play.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='foil_roll_in_box',hands=2,holding=.0341,squeeze=[.031,.037],head=[0,-.56,.69],
           title='Keep the open carton in the left gripper. Put the silver foil roll fully inside it with both ends down and release the roll.',
           floor=-.74,exposure=.9,objects=[
               dict(name='foil',model='kitchen_foil',at=[.082,-.076,.422],yaw=26,**loose('metal',.117)),
               dict(name='carton',model='kitchen_carton',at=[0,0,.294],**loose('paper',.036)),
               dict(name='desk',model='breaker_bench',at=[0,0,0]),
               dict(name='room',model=('case_room',dict(back=.55)),at=[0,0,-.741])],
           views=[dict(eye=(.13,-.665,.688),target=(.018,0,.325),fov=46),
                  dict(eye=(-.45,-.405,.59),target=(0,0,.33),fov=48)])


def success(r):
    A,p=r.frame('carton')
    B,q=r.frame('foil')
    ends=(q-p+np.array([[-.151],[.151]])*B[:,0])@A
    return dict(inside=np.max(abs(ends[:,0]))<.1528 and np.max(abs(ends[:,1]))<.0025,
                down=np.max(abs(ends[:,2]+.002))<.0015,
                held=p[2]>.04 and np.linalg.norm(r.frame('hand2')[1]-p)<.156,
                released=np.linalg.norm(r.local(r.frame('hand')[1], 'foil')[1:])>.055,
                steady=max(r.speed('carton'),r.speed('foil'))<.02)
