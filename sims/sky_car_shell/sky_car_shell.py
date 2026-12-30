"""Source: https://assembly-101.github.io/ (dataset) | 202–206 s | Licence: CC BY-NC 4.0

Assembly101 CC BY-NC 4.0 non-commercial. pablovela5620/
assembly101-720p sequence nusar-2021_action_both_9016-a24_9016_user_id_2021-02-17_135905,
C10115 and C10118, 202–206 s. Stop before the yellow bumper and screws.
The second hand steadies the other end. Here the car rolls free.

Top view at 203 s, 280 px crop enlarged to 380 px. About 160 x 94 px
for chassis and 90 x 90 px shell. Estimate 1 mm/px by finger width.
Side view suggests wheels about 22% of car length. Motor housing and
screw hole visible from above. Estimate 9 mm bore, 0.8 mm side play,
1 mm end play. Underside stops, mass, axle drag and shape approximated.
Rendered wheels use the red hub colour throughout. Loose bumper, screws, decal sheet and other shell off the working area
omitted. Our path grips the deck across its short length.
"""
import numpy as np
from engine.materials import loose

START=[.136,.054,-.0209]
YAW=-16
scene=dict(title='Fit the blue body panel over the wheels at the end of the toy car with the hole in the brown block. Leave it level with the screw holes lined up and let go.',
           task='sky_car_shell',clearance=.8,exposure=.77,
           objects=[dict(name='shell',model='sky_shell',at=START,yaw=YAW,**loose('plastic',.042)),
                    dict(name='car',model='roadster',at=[0,0,.0001],**loose('plastic',.128),
                         joints={'wheel'+str(i):dict(mass=.014,friction=.0006,damping=.00008,mu=.9) for i in range(4)}),
                    dict(name='desk',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.258,-.4,.275),target=(.074,.012,.036),fov=41),dict(wrist=1)])


def success(r):
    R,t=r.frame('shell')
    B,p=r.frame('car')
    corners=np.array([[x,y,.046] for x in [.023,.075] for y in [-.026,.026]])
    err=(corners@R.T+t-p)@B-corners
    return dict(level=np.max(abs(err[:,2]))<.001,aligned=np.linalg.norm(err[:,:2],axis=1).max()<.0018,
                upright=r.tilt('car')<6,still=r.speed('shell')<.015 and r.speed('car')<.015,
                released=np.linalg.norm(r.points('shell','hand'),axis=1).min()>.035)
