"""Source: https://huggingface.co/datasets/OpenDriveLab/FreeTacMan (dataset) | 0.6–7.5 s | Licence: MIT

FreeTacMan Slot_10 0.6–7.5 s (MIT).
Strip 2: square cup about 100 px, nearest bent end 90 px and ~15 px
thick, with smaller crossed keys. Assume 5 mm key, 32 mm arm and 42 mm cup
allowing perspective. Strip 4: two larger keys, spacing 20 px, 14 px larger key (native 4.4 s).
Depth, lean, hole fit and lengths estimated. The two visible shafts are about 20 pixels apart. With an 8 mm large
key at 14 pixels this gives 11.5 mm pitch. Four further holes visible at 7.3 s.
The hidden third bore is estimated at 6.3 mm for 5 mm flats (0.26 mm
corner clearance). The arm and keys obscure the tip during insertion.
The path is ours. The handheld FreeTacMan trajectory reports 25 mm at
grasp including tactile pads. The Franka grips across the bent end with
a different hand and draws the long stem upright over the rack.
The engine omits eight possible pairs between the base links (0–2) and
the cup, rack and second standing key. They are remote from one another
on the demonstration. All seven keys and both holders move freely.
"""
import numpy as np
from engine.materials import loose

START = [.078,-.01,.185,0,0,0,1,.06]


# Short keys lean on each other and the rim. Poses settled in the engine.
LEAN = {
    'key': [0.05819175, 0.0167337, 0.00495967, 0.14255477, 0.36289532, -0.36679418, 0.84465801],
    'small': [0.08450117, 0.01282274, 0.00419581, -0.26171249, -0.0387644, 0.96257839, -0.05870889],
    'middle': [0.08508171, 0.01754988, 0.0039878, 0.26561586, 0.09103835, -0.07052304, 0.95717644],
    'thin': [0.09301518, 0.00900442, 0.00397363, -0.32441132, -0.05425235, 0.94427105, 0.01289018],
    'fine': [0.08208449, 0.01794736, 0.00367944, -0.24173039, -0.05107667, 0.94807131, 0.20029573],
}


def key(name,size,length,arm,x,y,yaw):
    mass = .866*size**2*(length+arm-0.54*size)*7.8e-6
    pose = LEAN.get(name)
    place = dict(at=pose[:3],quat=pose[3:]) if pose else dict(at=[x/1000,y/1000,.00315],yaw=yaw)
    return dict(name=name,model=('wooden_key',dict(size=size,length=length,arm=arm)),
                **place,**loose('metal',mass))


scene = dict(
    title='Move the largest black hex key from the square cup into the first empty hole beside the two larger keys in the white rack. Seat it fully and let go.',
    task='black_key_rack', clearance=.26, exposure=.55,
    objects=[
        key('key',5,95,32,75,-10,-58),
        key('small',4,83,28,72,5,179),
        key('middle',3,74,22,82,4,-25),
        key('thin',2.5,66,19,65,-2,101),
        key('fine',2,58,16,78,10,150),
        key('large',8,120,40,-91.5,0,100),
        key('next',6,106,36,-80,0,95),
        dict(name='cup',model='key_cup',at=[.075,0,.0001],**loose('plastic',.021)),
        dict(name='rack',model='key_rack',at=[-.08,0,.0001],**loose('plastic',.053)),
        dict(name='bench',model='wooden_bench',at=[0,0,0])],
    views=[dict(eye=(.11,-.34,.38),target=(0,0,.044),fov=43),dict(wrist=1)])


def success(r):
    R,t = r.frame('key')
    p = r.local([t,t+.030*R[:,2]], 'rack')
    return dict(seated=abs(p[0,2]-.003)<.001 and np.max(np.linalg.norm(p[:,:2]-[.0115,0],axis=1))<.00055,
                standing=r.tilt('rack')<10, still=r.speed('key')<.01,
                released=np.linalg.norm(r.points('key','hand'),axis=1).min()>.03)
