"""Source: https://archive.org/details/brother-computerized-sewing-machine-instructional-video-2015-brother-dvd-video | 115–121 s, 384–391 s | Licence: CC0 1.0

Brother Computerized Sewing Machine Instructional Video,
XG0831001.mp4, 115–121 s, 384–391 s. Archive.org item
brother-computerized-sewing-machine-instructional-video-2015-brother-dvd-video,
licenseurl CC0 1.0. Start in hand. Stop before the second hand adds a cap.
In the 360 px strip the flange is about 60 px and bore 12–13 px.
Assume 30 mm flange, 36 mm length. Pin about 4 mm over the free end,
5.2 mm at the shoulder. Tilt estimated from the angle to the machine
edge. Pin held in its raised position. STAND-IN: loose thread tail omitted,
wound thread rigid. Path, friction and mass estimated.
"""
import numpy as np
from engine.materials import loose

START=[-.135,-.048,.365]
ANGLE=-38
a=np.radians(ANGLE)/2
PIN=np.array([0.,0.,.291])
AXIS=np.array([-np.cos(np.radians(8)),0,-np.sin(np.radians(8))])
scene=dict(title='Fit the red spool all the way onto the long white pin against its support. Let go with the label facing the free end of the pin.',
           task='red_upper_thread',holding=.0275,clearance=.6,exposure=.64,
           objects=[dict(name='spool',model='upper_spool',at=START,quat=[0,np.sin(a),0,np.cos(a)],**loose('plastic',.022)),
                    dict(name='machine',model='upper_machine',at=[0,0,0]),
                    dict(name='desk',model=('table',dict(x0=-.49,x1=.41,y0=-.31,y1=.31)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(-.24,-.36,.48),target=(-.073,0,.29),fov=37),dict(wrist=1)])


def success(r):
    R,t=r.frame('spool')
    ends=t+np.outer([-.018,.018],R[:,2])-PIN
    along=ends@AXIS
    return dict(home=-.0002<along[0]<.0025, label_out=R[:,2]@AXIS>.997,
                threaded=np.max(np.linalg.norm(ends-np.outer(along,AXIS),axis=1))<.00135,
                still=r.speed('spool')<.015,
                released=np.linalg.norm(r.points('spool','hand'),axis=1).min()>.035)
