"""Source: https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Assemble_Mouse (dataset) | 12–57 s | Licence: Apache-2.0

Unitree G1 Dex1 Assemble Mouse ep 50, 12–57 s, Apache-2.0.
USB A plug scale, 12 x 4.5; envelope 58 x 102, cover height 19.
The left hand's handoff is replaced by an upright receiver and high grip mat.
Guesses: interior guide layout, snap geometry and material, weights, friction.
Battery already installed, electrically inactive. No preload target.
Both paths are ours. The original bimanual handoff is omitted.
12.7 x 5.1 opening, 0.35 and 0.30 per side. The receiver must bottom
out and the skirt seat at all four corners with the gripper away.
"""
import numpy as np
from engine.solids import box
from engine.materials import loose


def clip(s):
    p,c=box((.0008,.005,.010),(1,1,7))
    h=p[:,2]+.005
    p[:,0]+=s*(.023+np.interp(h,[0,.0057,.00714,.010],[0,0,.00065,0]))
    p[:,2]+=.018
    return dict(name=f'tab{s}',parent='mouse',stuff='pp',
                material=dict(young=1.5e9,nu=.4,density=905,mu=.32,radius=.0004),
                bricks=(p,c),pins=np.flatnonzero(h==h.min()),start=p+[0,0,.00005],
                colour=(.055,.055,.06))


scene=dict(title='Seat the USB receiver fully in its slot beside the battery and snap the mouse cover shut. Move the gripper clear of the mouse.',
           task='receiver_in_mouse', start_over='path first', exposure=.55, clearance=.30,
           objects=[dict(name='mouse',model='wireless_mouse',at=[0,0,.00005],**loose('plastic',.073,glide=.8)),
                    dict(name='receiver',model='mouse_receiver',at=[-.108,-.015,.00005],**loose('plastic',.002)),
                    dict(name='cover',model='mouse_cover',at=[.127,.022,.00005],**loose('plastic',.022)),
                    dict(name='bench',model='wire_bench',at=[0,0,0])],
           sheets=[clip(-1),clip(1)],
           views=[dict(eye=(.11,-.39,.405),target=(0,0,.018),fov=44),dict(wrist=1)])


def success(r):
    def error(n,points,offset):
        A,b=r.frame(n)
        return np.max(np.linalg.norm(r.local(points@A.T+b,'mouse')-points-offset,axis=1))
    edges=np.array([[x,y,0] for x in (-.023,.023) for y in (-.034,.034)])
    plug=np.array([[0,0,z] for z in (0,.012)])
    return dict(inserted=error('receiver',plug,[.011,0,.006])<.0008,
                closed=error('cover',edges,[0,0,.018])<.00085,
                released=r.distance('hand','cover')>.065,
                still=all(r.speed(n)<.01 for n in ('mouse','cover','receiver')))
