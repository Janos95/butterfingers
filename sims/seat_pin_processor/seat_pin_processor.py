"""Source: https://www.youtube.com/watch?v=yDoq0-LtWEk | 114–144 s | Licence: CC BY

YouTube yDoq0-LtWEk 114–144 s, CC BY. Already
held and oriented. 40 mm AM4 package, 1 mm pitch (LOTES socket
introduction p54), drop 1.6 mm and 0.30 radial play estimated. Outer
148 pins rigid, other pins and damage omitted. Fixed board. Lever
retention represented by joint catch, no internal socket cam. Lever
length estimated against package, force guessed. Franka path ours.
"""
import numpy as np
from engine.materials import loose,hinge,catch

scene=dict(title='Seat the square processor flat in the black socket with its gold corner mark nearest the lever hinge. Leave the silver lever latched down and the gripper clear.',
    task='seat_pin_processor',exposure=.62,holding=.04008,
    objects=[dict(name='chip',model='pin_package',at=[.043,-.042,.056],**loose('metal',.038)),
             dict(name='socket',model='pin_socket',at=[0,0,0]),
             dict(name='board',model='socket_board',at=[0,0,0],
                  joints=dict(lever=dict(**hinge(.003,.048,friction=.016,damping=.0012),
                                         **catch(2.5,.048,near=.022),stiffness=.005,rest=1.3)))],
    views=[dict(eye=(-.194,-.257,.269),target=(0,-.01,.014),fov=40),dict(wrist=1)])


def success(r):
    R,t=r.frame('chip')
    corners=np.array([[-.019,-.019,0],[-.019,.019,0],[.019,-.019,0],[.019,.019,0]])
    diff=t+corners@R.T-corners
    return dict(aligned=np.max(np.linalg.norm(diff[:,:2],axis=1))<.00033,
                flat=np.max(abs(diff[:,2]))<.00009,latched=abs(r.angle('board/lever'))<1.2,
                still=r.speed('chip')<.004,clear=np.linalg.norm(r.frame('hand')[1])>.065)
