"""Source: https://huggingface.co/datasets/EgoSteer/EgoSteer-RealWorld (dataset) | 208–216.3 s (file 703) | Licence: Apache-2.0

EgoSteer-RealWorld 52453 at file 703 208.2 s, Apache-2.0.
Head camera 640x480: badge 28 x 50 px, web 7–8 px, head 68 px,
base 58 px. Chest shows neck and chin, 115 px head to 97 px base.
Nominal 54 x 90 mm badge. Twin swivels on the clip. The recording uses
two arms. This one-arm path takes the far arc off centre and uses the
crown to split the two hanging sides. Geometric estimates include the
nose, 146 mm wide crown and 15 x 1.08 mm woven strip; guessed mass,
drape, friction and swivel geometry. The first pose is an open oval
resting on edge. A turn around the head below the chin is required.
"""
from engine.strands import webbing
import numpy as np


WEB = dict(weight=.33, along=6500., across=2600.,
    both=0., shear=80., lock=3., bend=(1.1e-5, 7e-6), poisson=.1, slow=0.,
    bends=0., stuck=6., rub=(60., 35., 1.6), grow=4., fold=.00008,
    half=.00054, core=.00018, firm=360., side=1e8, mu=.49, crease=0.)


def ribbon():
    a=np.linspace(np.arcsin(.010/.165),2*np.pi-np.arcsin(.010/.165),1001)
    xy=np.column_stack([.165*np.sin(a),-.115-.086*np.cos(a)])
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    u=np.linspace(0,s[-1],99)
    p=np.column_stack([np.interp(u,s,xy[:,0]),np.interp(u,s,xy[:,1]),np.full(len(u),.0081)])
    return webbing('strap',p,np.tile([0.,0.,1.],(len(p),1)),s[-1],.015,WEB,
                   sewn={'badge/right':[0],'badge/left':[-1]},colour=(.94,.133,.016))


scene=dict(task='badge_over_head',exposure=.65,start_over='path first',
    title='Put the orange badge lanyard around the neck of the white display head. Leave the head standing with the card in front and let go.',
    objects=[dict(name='head',model='display_form',at=[0,.094,.00005],mass=.18,friction=.52),
             dict(name='badge',model='swivel_id',at=[0,-.201,.00005],mass=.014,friction=.32,
                  joints={n:dict(mass=.0008,friction=.000015,damping=.000002,mu=.32,q0=0.) for n in ('left','right')}),
             dict(name='desk',model='badge_stand_desk',at=[0,0,0])],sheets=[ribbon()],
    views=[dict(eye=(.03,-.7,.79),target=(0,-.05,.118),fov=46),dict(wrist=1)])


def success(r):
    path = r.sheet('strap').p.reshape(-1, 3, 3)[:, 1]
    p = r.local(path, 'head')
    q = np.roll(p, -1, axis=0)
    sweep = np.arctan2(p[:, 0]*q[:, 1]-p[:, 1]*q[:, 0], (p[:, :2]*q[:, :2]).sum(axis=1))
    A, b = r.frame('badge')
    badge = r.local(b + A @ [0, -.060, .0008], 'head')
    return dict(around=abs(sweep.sum()) > np.pi, below_chin=p[:, 2].max() < .098,
                standing=r.tilt('head') < 10, in_front=badge[1] < -.045,
                released=np.linalg.norm(path-r.track('hand')[-1], axis=1).min() > .04)

