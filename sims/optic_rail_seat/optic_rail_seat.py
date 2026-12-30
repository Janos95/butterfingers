"""Source: https://commons.wikimedia.org/wiki/File:Optics_Lab_Equipment_tutorial_-_Part_1_of_2.webm | 226.5–240.5 s | Licence: CC BY 3.0

liudr, Optics Lab Equipment tutorial - Part 1 of 2, Wikimedia
Commons, 226.5–240.5 s, CC BY 3.0. Begin with the carrier in hand as at
229.1 s, finish before tightening. Grasp across the ends with one hand.
At 229.1 s the carrier spans ~58 pixels against a ~20 px breadboard pitch
(assumed 25 mm), rail about two pitches. Estimate 68 x 48 mm carrier on
45 mm rail, 3 mm undercut and 0.45 mm lateral play. Hidden section, mass
and tilt estimated. The screw and gib stay in their loose position.
The breadboard has a shortened field of holes. Franka path is ours.
"""
import numpy as np
from engine.materials import loose

START=[-.038,.017,.069]
ANGLE=-19
a=np.radians(ANGLE)/2
scene=dict(title='Fit the black carrier flat on the optical rail with its loose screw on the near side, then let go.',
           task='optic_rail_seat',holding=.0481,clearance=.4,exposure=.78,
           objects=[dict(name='carrier',model='optic_carrier',at=START,quat=[np.sin(a),0,0,np.cos(a)],**loose('metal',.151)),
                    dict(name='rail',model='optic_bench',at=[0,0,0]),
                    dict(name='room',model=('work_hall',dict(back='red_brick',y1=.54)),at=[0,0,0])],
           views=[dict(eye=(.22,-.35,.23),target=(0,0,.035),fov=39),dict(wrist=1)])


def success(r):
    R,t=r.frame('carrier')
    ends=np.array([[-.024,0,0],[.024,0,0]])@R.T+t
    corners=np.array([[x,y,0] for x in [-.024,.024] for y in [-.022,.022]])@R.T+t
    return dict(on_track=np.max(abs(ends[:,0]))<.321 and np.max(abs(ends[:,1]))<.0007,
                flat=np.max(abs(corners[:,2]-.020))<.00055 and R[2,2]>.999,
                screw_near=R[1,1]>.999,still=r.speed('carrier')<.015,
                released=np.linalg.norm(r.points('carrier','hand'),axis=1).min()>.035)
