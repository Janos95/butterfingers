"""Source: https://archive.org/details/AssemblyLinesPodcast15 | 396–402 s, 412–420 s | Licence: CC BY-NC-SA 3.0

Chris Torrence, archive.org/details/AssemblyLinesPodcast15
396-402, 412-420 s, CAD 60-170 s. CC BY-NC-SA 3.0, noncommercial share alike.
Face ~150 x 80 px in 350 px CAD frame, stick opening ~44 px. Assume
112 x 56, port 6.6 for ~5 lead, M3 fasteners, 3.7 clearance holes.
Unfastened. Stick centred, controls rigid, internal jumpers omitted,
straight corners, loose base instead of second hand. Franka path ours.
"""
import numpy as np
from engine.materials import loose

scene=dict(title='Close the black joystick case flush with all four screw holes aligned, the stick through the round opening and the grey cord in its rear notch. Leave the gripper clear.',
    task='close_joystick',holding=.05608,exposure=.61,
    objects=[dict(name='lid',model='joystick_top',at=[.012,-.017,.052],yaw=14,**loose('plastic',.067)),
             dict(name='base',model='joystick_base',at=[0,0,.00004],**loose('plastic',.124)),
             dict(name='bench',model='toy_table',at=[0,0,0])],
    cables=[dict(name='lead',radius=.0024,density=.032,EI=.00008,friction=.5,step=.006,
                 start=dict(to='base',at=[.026,.019,.016],dir=[0,1,0]),
                 points=[[.026,.042,.015],[.026,.087,.003],[.022,.14,.0025],[-.025,.23,.0025]],
                 end=dict(to='world',at=[-.044,.36,.0025],dir=[0,-1,0]))],
    views=[dict(eye=(-.153,-.251,.208),target=(0,0,.031),fov=39),dict(wrist=1)])


def success(r):
    R,t=r.frame('lid')
    posts=np.array([[x,y,0] for x in (-.05,.05) for y in (-.022,.022)])
    error=r.local(t+posts@R.T,'base')-posts
    wire=r.local(r.nodes[-1,:,:3],'base')
    p=wire[np.argmin(abs(wire[:,1]-.027))]
    return dict(aligned=np.linalg.norm(error[:,:2],axis=1).max()<.00065,
                flush=max(abs(error[:,2]-.016))<.00055,
                lead=abs(p[1]-.027)<.004 and max(abs(p[[0,2]]-[.026,.016]))<.001,
                still=max(r.speed(k) for k in ('base','lid'))<.005,
                clear=np.linalg.norm(t-r.frame('hand')[1])>.105)
