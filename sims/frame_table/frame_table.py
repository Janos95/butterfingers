"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0116/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18890.600,18901.040 | 18890.600–18901.040 s | Licence: CC BY 4.0

Pick up the photo frame from the coffee table. Recording: hifi3_pick_up_the_photo_frame_from_the_coffee_table.

The frame lies on its back with one corner over the edge of the low table. The lower jaw goes under that corner, the upper one over it; they close on
the near short side of the frame (gap 17 mm: the border is as thick as that) and lift it. Frame and table are measured in the wrist video, to about 1 cm.
"""
from math import cos, radians, sin

import numpy as np

from engine.success import in_jaws

YAW, PLACE, SIZE = 36., (.0725, .2630), (.115, .153)     # the frame's upper end points away to the left
TABLE, TURN = (-.268, .420), 2.


def wall(x, y, z=0.):
    """A place in the room, seen from a point of its back wall: x along the wall, y into it."""
    a = radians(3)
    return [.47+x*cos(a)-y*sin(a), .815+x*sin(a)+y*cos(a), z-.42]


scene = dict(
    title='Pick up the photo frame from the coffee table', task='hifi3_pick_up_the_photo_frame_from_the_coffee_table', exposure=1.15,
    objects=[
        dict(name='frame', model=('picture_frame', dict(size=SIZE)), at=[*PLACE, 0], yaw=YAW, mass=.16, friction=.6),
        dict(name='table', model='rim_table', at=[*TABLE, 0], yaw=TURN),
        dict(name='tissues', model='tissue_drum', at=[.020, .580, .0002]),
        dict(name='sofa', model='striped_sofa', at=[.678, -.566, -.42], yaw=-79),
        dict(name='cushions', model='corner_cushion', at=wall(.35, -.155), yaw=3),
        dict(name='fan', model='stand_fan', at=wall(-1.75, -.35), yaw=150),
        dict(name='room', model=('blind_room', dict(x0=-3.0, x1=1.17, y0=-3.0, y1=0., window=(-2.2, -.38))), at=wall(0, 0), yaw=3),
    ],
    views=[dict(eye=(.62, -.42, .62), target=(.02, .32, .0), fov=52), dict(eye=(-.42, -.25, .42), target=(.06, .28, .03), fov=50)],
)


def success(r):
    p, a, b = r.points('frame'), r.points('frame', 'hand'), r.points('frame', 'hand', -min(150, len(r.states)))        # in the world; from the hand, now and 1.5 s ago
    q = r.local(r.frame('hand')[1], 'frame')                                     # the middle between the pads, seen from the frame
    return dict(lifted=p[:, 2].min() > .03, held=bool(abs(q[0]) < SIZE[0]/2 and abs(q[1]) < SIZE[1]/2 and -.004 < q[2] < .022) or in_jaws(r, 'frame'),
                steady_in_hand=np.linalg.norm(a-b, axis=1).max() < .008, height_m=p[:, 2].min())
