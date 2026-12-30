"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0325/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15693.920,15703.840 | 15693.920–15703.840 s | Licence: CC BY 4.0

Turn over the picture frame, right hand. Recording: hifi3_turn_over_the_picture_frame.

Test only: held-out recording. The frame lies face down, one corner over the table's edge. The jaws pinch its near side from above and below at 3.0 s,
lift it, roll by 180 degrees until 5.6 s and let go of it at 6.7 s, face up. Its corners and the table's edge were located in the wrist video, to
about 1 cm; within that, the frame's place and the table's height were chosen so that the jaws catch the near side (a few mm higher or further and they
miss it). Friction .6 is a guess. In the recording the frame also swings by some 50 degrees about the pinch while it stands on edge.
"""
from math import cos, radians, sin

import numpy as np

SIZE, DEPTH = (.107, .150), .0165
EDGE, YAW, WIDTH = (.070, .2300), -13.3, .70             # a point of the table's near edge, the table's turn and width
a = radians(-23)                                         # the frame's turn; it lies on its face, so it is rolled by 180 degrees about its long side

scene = dict(
    title='Turn over the picture frame', task='hifi3_turn_over_the_picture_frame', exposure=1.1,
    objects=[
        dict(name='frame', model=('picture_frame', dict(size=SIZE, depth=DEPTH, art='trees', fine=.008)), at=[.0948, .2692, DEPTH+.0002], quat=[-sin(a/2), cos(a/2), 0, 0], mass=.14, friction=.6),
        dict(name='table', model=('white_leg_table', dict(width=WIDTH)), at=[*EDGE, 0], yaw=YAW),
        dict(name='railing', model=('railing', dict(length=4.4)), at=[.92, .75, -.74], yaw=YAW+90),
        dict(name='chair', model='office_chair', at=[-.95, 1.35, -.74], yaw=30),
        dict(name='far_table', model=('white_leg_table', dict(width=1.2, depth=.6)), at=[-.55, 3.1, .0], yaw=YAW),
        dict(name='room', model=('loft', dict(floor='planks', back='white', left='brick', right='windows', x0=-2.6, x1=2.4, y0=-2.4, y1=4.2)), at=[0, 0, -.74], yaw=YAW),
    ],
    views=[dict(eye=(.55, -.35, .50), target=(.12, .20, .03), fov=55), dict(eye=(-.30, -.12, .34), target=(.12, .22, .03), fov=52)],
)


def success(r):
    p, q = r.points('frame'), r.points('frame', 'table')
    return dict(hand_clear=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .05, set_down=r.falls('frame') < 1.3,
                on_table=abs(p[:, 2].min()) < .003 and abs(q[:, 0].mean()) < WIDTH/2 and q[:, 1].mean() > .01, face_up=r.tilt('frame') < 3,
                still=r.speed('frame') < .02, released=r.distance('hand', 'frame') > .10)
