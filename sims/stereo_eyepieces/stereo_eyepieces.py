"""Source: https://diode.zone/videos/watch/599f13e7-9b47-4ef9-ae99-f826279bba3d | 107–150 s | Licence: CC BY-SA 4.0

uglyhack, Microscope!, CC BY-SA 4.0, 107-150 s.
Own path, estimated 76 mm ring, 30 mm oculars, 45 degree tubes.
Assume column stop set, free ring and seated
dust caps. Omit set screws, camera, Barlow lens and ring light.
Assume .25 mm post clearance, .24 mm ring and .16 mm eyepiece play.
Entry bevels estimated at 1.24 mm on tubes and 1 mm on barrels.
"""
import numpy as np
from engine.materials import loose

scene=dict(task='stereo_eyepieces',clearance=.16,exposure=.7,
    title='Assemble the microscope with the white ring holder on the column and the head seated in the ring. Leave both black dust caps on the desk and one eyepiece flush in each slanted tube, then let go.',
    objects=[
        dict(name='scope', model='microscope_column',at=[0,0,0],**loose('lacquer',3.8)),
        dict(name='holder',model='microscope_holder',at=[-.197,-.028,0],**loose('lacquer',.52)),
        dict(name='head',model='microscope_head',at=[.206,.067,0],**loose('lacquer',1.5)),
        dict(name='left_cap', model='dust_plug',at=[.174,.021,.225],
             quat=[.38268343,0,0,.92387953],**loose('plastic',.016)),
        dict(name='right_cap',model='dust_plug',at=[.238,.021,.225],
             quat=[.38268343,0,0,.92387953],**loose('plastic',.016)),
        dict(name='first', model='eyepiece',at=[.181,-.129,0],**loose('metal',.086)),
        dict(name='second',model='eyepiece',at=[.249,-.108,0],**loose('metal',.086)),
        dict(name='table',model='white_desk',at=[0,0,0]),
        dict(name='room',model='loft',at=[0,0,-.75])],
    views=[dict(eye=(-.4,-.66,.52),target=(.05,0,.19),fov=45)])


def success(r):
    from scipy.spatial import cKDTree
    R,t=r.frame('head')
    axis=R@np.array([0,-1.,1.])/np.sqrt(2)
    occupied=set()
    for obj in ('first','second'):
        A,p=r.frame(obj)
        for side in (-1,1):
            mouth=t+R@[side*.032,-.046,.225]
            shoulder=p+.028*A[:,2]
            if np.linalg.norm(shoulder-mouth)<.001 and np.linalg.norm(p-mouth+.028*axis)<.001:
                occupied.add(side)
    parts=('first','second','left_cap','right_cap','holder','head')
    def on_desk(obj):
        x,y,_=r.frame(obj)[1]
        return abs(x)<.39 and abs(y)<.30 and abs(r.points(obj)[:,2].min())<.001
    H,h=r.frame('holder')
    jaws=np.vstack([r.points(n) for n in ("jaw_left","jaw_right")])
    work=np.vstack([r.points(o) for o in parts])
    return dict(caps_down=on_desk('left_cap') and on_desk('right_cap'),
                both_seated=len(occupied)==2,standing=r.tilt('scope')<3,
                holder=np.linalg.norm(r.local(h+H@[0,.127,0],'scope')-[0,.173,.174])<.001,
                head=np.linalg.norm(r.local(t,'holder')-[0,0,-.062])<.0015 and r.tilt('head')<1,
                still=max(r.speed(o) for o in parts)<.02,
                released=cKDTree(work).query(jaws,distance_upper_bound=.01)[0].min()>.01)
