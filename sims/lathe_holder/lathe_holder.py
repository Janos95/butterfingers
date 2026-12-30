"""Source: https://tube-enseignement-professionnel.apps.education.fr/videos/watch/49214805-6627-4794-96ee-5fa2bf21be47 | 51.8–59.8 s | Licence: CC BY-NC 4.0

wc6b_2. TR - Montage des outils Tour Traditionnel, fregonese_eric,
PeerTube education.fr 49214805-6627-4794-96ee-5fa2bf21be47, 51.8–59.8 s,
CC BY-NC 4.0. At 54.3 s roughly 100 px across the toothed post, 59.6 s
~90 px post and ~110 px block length. Assumed size A, 60.6 mm major
diameter. Counted 40 teeth (9° pitch) on the exposed rim at 54.3 s:
unwrap the ellipse clockwise from image right (radii ~50 x 44 px),
count one dark notch per tooth over a full revolution. Flank play,
hook return, masses and z estimated.
Start held as at 56 s. Slack collar free in place of the steadying hand.
The pin is integral, no tightening or cutting operation.
"""
import numpy as np
from engine.materials import loose

centre=np.array([.491,.028,.056])
view=dict(eye=(.235,-.336,.408),target=(.45,.005,.111),fov=43)
yaw=-19
def turn(a):
    c,s=np.cos(np.radians(a)),np.sin(np.radians(a))
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])


grasp=np.array([-.044,0,.035])
first=centre+[-.062,-.062,.124]
scene=dict(task='lathe_holder',metric_contacts=True,holding=.072,
           title='Seat the steel tool holder flat on the left shoulder of the lathe post, with its teeth meshed and both collar hooks inside the side grooves. Leave it released.',
           objects=[dict(name='block',model='lathe_holder',at=first.tolist(),yaw=yaw,**loose('metal',.79)),
                    dict(name='ring',model='clamp_ring',at=(centre+[0,0,.000025]).tolist(),**loose('metal',.20)),
                    dict(name='post',model='tool_holder_turret',at=[.491,.028,0]),
                    dict(name='bench',model='cotter_bench',at=[0,0,0])],
           views=[view,dict(wrist=True)])


def success(r):
    R,p=r.frame('block')
    yaw=np.degrees(np.arctan2(R[1,0],R[0,0]))
    feet=np.array([[x,y,0] for x in [-.062,-.032] for y in [-.033,.033]])@R.T+p
    H,b=r.frame('ring')
    lips=np.array([[-.0272,y,z] for y in [-.028,.028] for z in [.001,.043]])
    q=r.local(lips@H.T+b,'block')
    return dict(flat=np.max(abs(feet[:,2]-centre[2]))<.0005,
                mesh=np.linalg.norm((p-centre)[:2])<.00035 and abs((yaw+4.5)%9-4.5)<.40 and abs(yaw)<36,
                hooks=np.max(abs(q-lips))<.00072 and r.tilt('ring')<.6,
                free=np.min(np.linalg.norm(r.points('block','hand'),axis=1))>.028,
                still=max(r.speed('block'),r.speed('ring'))<.01)
