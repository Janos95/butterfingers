"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0103/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12466.480,12478.960 | 12466.480–12478.960 s | Licence: CC BY 4.0

hifi4_remove_the_storeroom_door_key__0103_823, 3.1–12.5 s (CC BY 4.0).
The wrist rolls to take the thin bow below the right-facing handle. Adopt dimensions
from the same hardware in store_room_key (19-frame fit). Straight withdrawal, no
turn visible. The blade is 9 x 2.5 mm in a 9.5 x 2.94 mm slot. Five independently sliding
pins press on the cuts at 5 mm pitch. Their profiles, springs, mass and the
hidden clearances are estimates. The door stays closed.

The glove replay uses the recorded right hand from 3.1 s, translated so the
pads centre on the bow at 7 s. At 7.8 s the hand has drawn back about 20 mm,
but the key has moved only 0.2 mm. The glove slides off with a 4 mm gap.
The Franka path is ours.
"""
import numpy as np
from engine.materials import hinge, loose, slide

P = [0, .34, .99]
scene = dict(
    title='Pull the small key completely out of the lock below the door handle and keep it in the gripper.',
    task='hifi4_remove_the_storeroom_door_key__0103_823', exposure=.5, floor=0, clearance=.22,
    objects=[dict(name='key', model='store_key', at=P, **loose('metal', .023)),
             dict(name='door', model='store_lock', at=P, joints=dict(
                 lever=hinge(.35, .12, stiffness=2., rest=.3),
                 **{f'pin{i}': slide(.00015, kind='bearing', stiffness=150., rest=-.001) for i in range(5)})),
             dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0, 0, 0])],
    views=[dict(eye=(.325, .105, 1.305), target=(0, .25, .997), fov=52),
           dict(eye=(-.23, .015, 1.102), target=(0, .252, 1.004), fov=48)])


def success(r):
    p = r.points('key', 'door')
    q = r.points('key', 'hand')
    gap = r.states[-1, r.index('hand'), 13]
    between = (abs(q[:, 0]) < gap/2+.001) & (abs(q[:, 1]) < .012) & (abs(q[:, 2]) < .012)
    return dict(clear=p[:, 1].max() < -.0136, held=between.any() and
                q[between, 0].min() < -gap/2+.001 and q[between, 0].max() > gap/2-.001)
