"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0093/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3672.480,3681.480 | 3672.480–3681.480 s | Licence: CC BY 4.0

Close the washing machine door. Recording: hifi4_close_the_washing_machine_door__0093_262, right hand.

Black front-loading Midea washing machine under curved wooden stairs, left-hinged round door (490 mm dia) starting
open ~114 deg beside a plastic-wrapped washing machine on the left. The right gripper (jaws closed, pure push)
approaches and touches the outer face of the open door around 2.8 s, pushes it smoothly shut to the right through
6.0 s (0 deg), holds briefly through 6.5 s, and pulls back cleanly by 7.5 s.
Top-left corner, panel seam and power button triangulated with locate.py (--tip 323,333) in w100/w120/w145 (2.4-4.8 mm
ray miss), yaw = -48.5 deg, shifted +50 mm along washer +y so closed door face meets fingertips at t=6.0 s. Floor at
z = -0.85 m (TABLE_Z = 0.650). Plastic-wrapped washer on left, boxes on right and curved stairs overhead match the video;
far room walls are guesses.
"""
from math import cos, radians, sin

import numpy as np

from engine.materials import hinge

FLOOR = -.850
WASHER = (0.4200, -0.0270)
YAW = -48.5


def at(x, y, z=0.):
    """Place in washer coordinates: origin on the floor under the middle of its front, front towards -y."""
    a = radians(YAW)
    c, s = cos(a), sin(a)
    return [WASHER[0]+c*x-s*y, WASHER[1]+s*x+c*y, FLOOR+z]


scene = dict(
    title='Close the washing machine door', task='hifi4_close_the_washing_machine_door__0093_262', exposure=1.3,
    objects=[
        dict(name='washer', model=('midea_washer', dict(side='left')), at=at(0, 0), yaw=YAW,
             joints={'door': {**hinge(3.0, .49, 'stiff'), 'angle': 103.}}),
        dict(name='wrapped', model='wrapped_washer', at=at(-.78, .08), yaw=YAW+6),
        dict(name='carton_a', model=('packed_carton', dict(size=(.42, .38, .40))), at=at(.62, .22), yaw=YAW-5),
        dict(name='carton_b', model=('packed_carton', dict(size=(.36, .34, .36))), at=at(.66, .64), yaw=YAW+12),
        dict(name='room', model=('stairs_nook', dict(x0=-2.4, x1=2.4, y0=-2.6, y1=1.4)), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.55, -.85, .45), target=(.35, -.05, -.30), fov=58),
           dict(eye=(.15, -1.15, .40), target=(.35, -.05, -.30), fov=56)],
)


def success(r):
    q = r.angle('washer/door')
    return dict(hand_clear=np.linalg.norm(r.points('washer/door')-r.frame('hand')[1], axis=1).min() > .05,
                closed=q < 3, still=abs(q-r.angle('washer/door', -50)) < .3,
                released=r.distance('hand', 'washer/door') > .15, door_deg=q)
