"""Source: https://assembly-101.github.io/ (dataset) | 202–207 s | Licence: CC BY-NC 4.0

Assembly101, CC BY-NC 4.0, pablovela5620/assembly101-720p
nusar-2021_action_both_9011-c03f_9011_user_id_2021-02-01_160239 C10115, C10095,
202–207 s, before fastening. Roller fixed as by the steadying hand,
driver in that hand omitted. Franka starts holding the cab.
At 202 s about 135 px overall, cab ~46 px wide, pad ~30 px across,
bore ~5 px behind pad centre. Assume 50 mm cab from fingers, 32 mm pad.
Hidden socket thickness, .6 mm side play, 6 mm step, mass estimated.
Dark insert already in the cab. Wheels and drum stationary with chassis.
"""
import numpy as np
from engine.materials import loose

scene = dict(task='roller_cab', holding=.0507, start_over='path first', exposure=.63, clearance=.6,
    title='Seat the windowed cab flat on the road roller with the sloping windshield facing the drum and the roof hole lined up with the screw hole below. Leave the cab free of the hand.',
    objects=[
        dict(name='cab',model='roller_cab',at=[.096,.094,.104],yaw=-68,**loose('plastic',.036)),
        dict(name='roller',model='road_roller',at=[0,0,0],yaw=-90),
        dict(name='table',model='work_table',at=[0,0,0]),
        dict(name='room',model=('loft',dict(x0=-2.,x1=2.,y0=-2.,y1=1.)),at=[0,0,-.75])],
    views=[dict(eye=(.232,-.36,.355),target=(.045,.036,.074),fov=38),
           dict(eye=(-.32,.16,.31),target=(.04,.03,.07),fov=41)])


def success(r):
    R,t=r.frame('cab')
    feet=np.array([[x,y,0] for x in (-.016,.016) for y in (-.016,.016)])
    p=r.local(feet@R.T+t,'roller')
    hole=r.local(R@[0,-.005,.039]+t,'roller')
    return dict(seated=np.max(abs(p[:,2]-.054))<.0008,
                facing_drum=np.max(abs(p[:,:2]-feet[:,:2]))<.001,
                aligned=np.linalg.norm(hole[:2]-[0,-.005])<.00115,
                still=r.speed('cab')<.02,released=r.distance('hand','cab')>.06)
