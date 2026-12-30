"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0204/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10657.080,10666.240 | 10657.080–10666.240 s | Licence: CC BY 4.0

Put the photo frame on the coffee table. Recording: hifi3_put_the_photo_frame_on_the_coffee_table.

The hand already holds the frame: the wrist video shows its near corner between the jaws, which clamp glass and backing (gap 5 mm, the border is
more than twice as thick) 36 mm inside one long side and 41 mm from the upper end. It carries the frame over the low table, lowers its far edge onto the
top (4.3 s) and opens; the frame drops flat, and the hand draws back. Where the frame lies in the hand was fitted to the video, to about 5 mm.
"""
from math import cos, radians, sin

import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

SIZE, DEPTH, LIP, SHEET = (.128, .177), .0145, .0020, .0058
LEAN, IN, END = 42., .0364, .0408                        # degrees between the frame's long side and the fingers; the pads' place in the frame
hand = np.load(SIMS/'frame_down/frame_down.npz')['initial_hand']
R, a, b = quat_mat(hand[3:7]), radians(LEAN), radians(-1.9)          # b: the frame's tilt that clears its near corner from the right finger's base
tip = np.array([[cos(b), 0, sin(b)], [0, 1, 0], [-sin(b), 0, cos(b)]])
turn = R @ tip @ np.array([[0, 0, -1], [-cos(a), -sin(a), 0], [-sin(a), cos(a), 0]])          # columns: the frame's axes; its picture faces the upper jaw
held = np.array([IN-SIZE[0]/2, SIZE[1]/2-END, DEPTH-LIP-SHEET/2])
TABLE, TURN = (.423, .379), -1.


def wall(x, y, z=0.):
    """A place in the room, seen from a point of its back wall: x along the wall, y into it."""
    return [.30+x, 1.10+y, z-.42]


scene = dict(
    title='Lay the photo frame on the coffee table with the picture facing up', task='hifi3_put_the_photo_frame_on_the_coffee_table', exposure=1.15, holding=SHEET,
    objects=[
        dict(name='frame', model=('picture_frame', dict(size=SIZE, depth=DEPTH, lip=LIP, sheet=SHEET, art='nature')), at=(hand[:3]-turn @ held-.0005*R[:, 0]).tolist(),
             quat=mat_quat(turn).tolist(), mass=.20, friction=.3),
        dict(name='table', model='rim_table', at=[*TABLE, 0], yaw=TURN),
        dict(name='cola', model='cola_bottle', at=[.76, .53, .0003]),
        dict(name='chair', model='wicker_chair', at=[-.380, .304, -.42], yaw=-15),
        dict(name='bench', model='slat_bench', at=[-.10, .824, -.42], yaw=8),
        dict(name='room', model=('blind_room', dict(x0=-2.0, x1=2.0, y0=-3.0, y1=0., window=(-.75, 1.5))), at=wall(0, 0)),
    ],
    views=[dict(eye=(.75, -.50, .70), target=(.12, .25, .08), fov=55), dict(eye=(-.45, -.30, .50), target=(.12, .32, .03), fov=52)],
)


def success(r):
    p, q = r.points('frame'), r.points('frame', 'table')
    inside = (abs(q[:, 0])/.470)**3.4+(abs(q[:, 1])/.247)**3.4
    return dict(hand_clear=np.linalg.norm(r.points('frame')-r.frame('hand')[1], axis=1).min() > .05,
                on_table=abs(p[:, 2].min()) < .003 and inside.max() < 1, face_up=r.tilt('frame') < 3, still=r.speed('frame') < .02, released=r.distance('hand', 'frame') > .10)
