"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-12-13/Wed_Dec_13_23%3A04%3A32_2023/recordings/MP4/22008760.mp4 | 0–6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID AUTOLab+7cb094d5+2023-12-13-23h-04m-32s, 0–6 s, CC BY 4.0.
Square towel about 15 green block widths across. External camera 2 shows
two green cuboids, flat yellow block and orange ring. Scale assumes 20 mm
blocks. Cloth thickness and masses estimated, rigid pieces, loose bowl.
"""
import numpy as np
from engine.materials import loose

pieces=['left','right','yellow','ring']
green=('block',dict(size=(.020,.020,.029),r=.001,rgb=(.05,.32,.25)))
scene=dict(task='AUTOLab+7cb094d5+2023-12-13-23h-04m-32s',exposure=.25,
           title='Wrap all four pieces in the white towel, lift the whole bundle clear of the table and set it down again with all four still inside. Let go.',
           sheets=[dict(name='towel',stuff='terry',size=(.30,.30),grid=.015,at=(0,0,.00295),colour=(.86,.86,.81))],
           objects=[dict(name='desk',model='wrap_table',at=[0,0,0]),
                    dict(name='bowl',model='towel_bowl',at=[-.226,.144,.0001],**loose('plastic',.084)),
                    dict(name='left',model=green,at=[-.015,-.006,.00595],yaw=18,**loose('wood',.007)),
                    dict(name='right',model=green,at=[.024,.016,.00595],yaw=23,**loose('wood',.007)),
                    dict(name='yellow',model=('block',dict(size=(.02,.02,.009),r=.001,rgb=(.93,.85,.02))),
                         at=[-.041,-.018,.00595],yaw=10,**loose('wood',.0024)),
                    dict(name='ring',model='towel_ring',at=[.043,-.013,.00595],**loose('wood',.0024))],
           views=[dict(eye=(.31,-.49,.53),target=(0,0,.065),fov=53),dict(wrist=1)])



def enclosed(c, r, name):
    # A projection of a single layer underneath a block would cover its
    # silhouette too. Require towel above AND below its central section.
    tri = c.p[c.tri]
    a,u,v = tri[:,0],tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
    cross = lambda x,y: x[:,0]*y[:,1]-x[:,1]*y[:,0]
    det = cross(u,v)
    good = abs(det)>1e-10
    den = np.where(good,det,1.)
    centre = r.points(name).mean(0)
    hits = 0
    for delta in [(0,0),(.006,0),(-.006,0),(0,.006),(0,-.006)]:
        d = centre[:2]+delta-a[:,:2]
        i,j = cross(d,v)/den,cross(u,d)/den
        heights = (a[:,2]+u[:,2]*i+v[:,2]*j)[good & (i>=0) & (j>=0) & (i+j<=1)]
        hits += int(np.any(heights<centre[2]) and np.any(heights>centre[2]))
    return hits>=4


def success(r):
    c=r.sheet('towel')
    low=np.minimum.reduce([r.track(n)[:,2] for n in pieces]+[c.x[:,:,2].min(1)])
    return dict(lifted_together=low.max()>.035,
                wrapped=all(enclosed(c,r,n) for n in pieces),
                down=c.touches('desk'),released=c.let_go(),still=c.still()<.006)
