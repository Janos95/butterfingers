"""Source: https://assembly-101.github.io/ (dataset) | 252.5–257 s | Licence: CC BY-NC 4.0

Assembly101 CC BY-NC 4.0 (non-commercial).
pablovela5620/assembly101-720p, nusar-2021_action_both_9011-a01_9011_user_id_2021-02-01_153724
C10115 and C10095, 252.5–257 s before fastening. At 53 s the detached
track is ~95 x 41 px, hole spacing 54 px. Estimate 110 x 46 mm and
64 mm pitch from hand scale. Red collars ~14 px across at ~65 px pitch.
Recess depth and play hidden, estimated 6 mm and .55 mm per side.
Own Franka path. Excavator held on its side as by the other hand, fixed
throughout in the pose used for the screws. Rigid moulded track assembly,
simplified boom and bucket, loose unthreaded screw blanks. Mass estimated.
"""
import numpy as np
from engine.materials import loose

scene = dict(
    title='Fit the loose black track flat against the yellow excavator with both screw holes lined up over the red mounts. Leave the screws on the table and move the hand away.',
    task='excavator_track', clearance=.55, start_over='path first', exposure=.7,
    objects=[
        dict(name='track', model='excavator_track', at=[-.223,-.066,.00005],yaw=6,**loose('plastic',.042)),
        dict(name='toy', model='excavator', at=[0,0,0],yaw=-68),
        dict(name='bolt1', model='spare_track_bolt', at=[-.171,-.082,.00805],yaw=54,**loose('plastic',.004)),
        dict(name='bolt2', model='spare_track_bolt', at=[-.023,-.079,.00805],yaw=-6,**loose('plastic',.004)),
        dict(name='table', model='work_table', at=[0,0,0]),
        dict(name='room', model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)), at=[0,0,-.75]),
    ],
    views=[dict(eye=(-.063,-.412,.52),target=(-.063,-.01,.04),fov=44),
           dict(eye=(.29,-.25,.35),target=(-.07,0,.045),fov=53)])


def success(r):
    R,t = r.frame('track')
    p = r.local(np.array([[0,-.032,0],[0,.032,0]]) @ R.T+t,'toy')
    return dict(aligned=np.all(np.hypot(p[:,0],abs(p[:,1])-.032)<.00075),
                seated=R[2,2]>.999 and np.all(abs(p[:,2]-.087)<.00065),
                still=r.speed('track')<.02, released=r.distance('hand','track')>.065,
                screws=all(abs(r.frame(n)[1][2]-.008)<.003 for n in ('bolt1','bolt2')))
