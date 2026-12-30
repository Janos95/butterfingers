"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 119–132 s | Licence: CC BY 4.0

HomER v2 757 (toloka/homer-v2, CC BY 4.0), 119–132 s.
Second closure after reopening and inspecting. At 124.6 s in an 880 px
view, cells about 100 px long, hull about 390 x 140 px. Assume AA 50 mm
and 200 x 72 mm hull. Three posts, deck lip and two battery guides.
Estimate 0.65 mm rim clearance, 1 mm guide play. Film uses a hand below
the hull. Here it rests loose on its drive and keel. Start partway through
closing after the leads are tucked in. STAND-IN one flexible lead for
two wires. Captive cells and motor included in hull. Screw fitting later.
Drive casing and markings simplified. Estimated weights and Franka path.
"""
import numpy as np
from engine.materials import loose
from engine.compile import mat_quat

START=np.array([.005,-.006,.073])
a,b=np.radians([-9.,19.])
ROT=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])@np.array(
    [[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
scene=dict(title='Close the toy boat with the green nose over the bow. Leave the deck flush all around, with the front screw hole and both rear holes over their posts, and let go.',
           task='speedboat_deck',holding=.0381,exposure=.69,clearance=.65,
           objects=[dict(name='deck',model='racer_deck',at=START.tolist(),quat=mat_quat(ROT).tolist(),**loose('plastic',.052)),
                    dict(name='hull',model='racer_hull',at=[0,0,.0001],**loose('plastic',.122)),
                    dict(name='table',model=('table',dict(x0=-.45,x1=.45,y0=-.3,y1=.3)),at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           cables=[dict(name='lead',radius=.001,density=.006,EI=2e-6,step=.007,friction=.45,rgb=(.64,.02,.018),
                        start=dict(to='hull',at=[.053,0,.028],dir=[1,0,0]),
                        points=[[.065,0,.026],[.079,-.004,.020],[.086,-.012,.026],[.086,-.017,.043]],
                        end=dict(to='deck',at=[.079,0,-.006],dir=[0,0,-1]))],
           views=[dict(eye=(.10,-.32,.28),target=(0,0,.056),fov=43),dict(wrist=1)])


def success(r):
    R,t=r.frame('deck')
    B,p=r.frame('hull')
    holes=np.array([[-.088,0,0],[.064,-.028,0],[.064,.028,0]])
    err=(holes@R.T+t-p)@B-holes
    return dict(flush=np.max(abs(err[:,2]-.040))<.00075,
                holes_aligned=np.linalg.norm(err[:,:2],axis=1).max()<.001,
                upright=r.tilt('hull')<8,still=r.speed('deck')<.015 and r.speed('hull')<.015,
                released=np.linalg.norm(r.points('deck','hand'),axis=1).min()>.035)
