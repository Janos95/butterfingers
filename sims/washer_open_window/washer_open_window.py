"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0053/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=907.280,916.320 | 907.280–916.320 s | Licence: CC BY 4.0

Open the washing machine door. Recording: hifi4_open_the_washing_machine_door__0053_62, left hand.

Black front-loading Midea washing machine in the loft by the big window, right-hinged round door (490 mm dia) starting closed.
The left gripper approaches the left rim of the round door (3.0 to 3.6 s), hooks and grips the beveled outer lip (18-24 mm gap),
pulls the door open swinging right along a 1.74 mm RMS circular arc (3.6 to 6.0 s, ~82 deg), releases cleanly by 6.6 s,
and steps back through 9.0 s.
Lean (-0.0442, -0.0363; 3.27 deg) and hinge (0.1865, 0.2726) measured from the 3D hand arc (r=0.429 m); washer top,
dial and drawer seam triangulated with locate.py (--tip 321,330) in w120/w140 (0.0-3.7 mm ray miss). Floor at z = -0.85 m
(TABLE_Z = 0.600). Surrounding bin, fan, jugs, cartons, decking and loft room match the video; far walls are guesses.
The Franka's path is ours, not the recorded one, which only hooked: it grips the rim of the door at its handle (fitting the path again would overwrite it).
"""
from math import cos, radians, sin

import numpy as np

from engine.materials import hinge

FLOOR = -.850
WASHER = (-0.0500, 0.3510)
YAW = -8.0


def at(x, y, z=0.):
    """Place in washer coordinates: origin on the floor under the middle of its front, front towards -y."""
    a = radians(YAW)
    c, s = cos(a), sin(a)
    return [WASHER[0]+c*x-s*y, WASHER[1]+s*x+c*y, FLOOR+z]


scene = dict(
    title='Open the washing machine door at least 65 degrees', task='hifi4_open_the_washing_machine_door__0053_62', exposure=1.3,
    objects=[
        dict(name='washer', model=('midea_washer', dict(lip=(.009, .020))), at=at(0, 0), yaw=YAW,
             joints={'door': {**hinge(3.0, .49, 'stiff'), 'angle': 0.}}),
        dict(name='bin', model='pedal_bin', at=at(-.55, .28), yaw=YAW+2),
        dict(name='fan', model='stand_fan', at=at(-1.22, .30), yaw=YAW+40),
        dict(name='carton', model=('packed_carton', dict(size=(.34, .42, .42))), at=at(-.88, .72), yaw=YAW-90),
        dict(name='jug_a', model='water_jug', at=at(.56, .20), yaw=YAW-15),
        dict(name='jug_b', model='water_jug', at=at(.84, .24), yaw=YAW+20),
        dict(name='jug_c', model='water_jug', at=at(.70, -.05), yaw=YAW-40),
        dict(name='board', model=('packed_carton', dict(size=(.05, .46, .80))), at=at(1.08, .48), yaw=YAW-90),
        dict(name='step', model='decking', at=at(1.55, -1.35), yaw=YAW+24),
        dict(name='room', model=('loft', dict(x0=-1.6, x1=2.6, y0=-2.6, y1=1.1)), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.55, -.95, .45), target=(.00, .30, -.30), fov=58),
           dict(eye=(1.05, -.65, .35), target=(.00, .30, -.30), fov=56)],
)


def success(r):
    q = r.angle('washer/door')
    return dict(hand_clear=np.linalg.norm(r.points('washer/door')-r.frame('hand')[1], axis=1).min() > .05,
                opened=q > 65, still=abs(q-r.angle('washer/door', -50)) < .3,
                released=r.distance('hand', 'washer/door') > .15, door_deg=q)
