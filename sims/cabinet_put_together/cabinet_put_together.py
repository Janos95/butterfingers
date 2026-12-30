"""Source: https://huggingface.co/datasets/IPEC-COMMUNITY/furniture_bench_dataset_lerobot (dataset) | 8.5–65 s, 27.2–64.5 s | Licence: Apache-2.0 + MIT

chain. Put the printed cabinet together: both doors onto its rods, stand it up, screw its top on. FurnitureBench episodes 1530 (8.5 to 65 s) and 4998 (27.2 to 64.5 s), Hugging Face IPEC-COMMUNITY/furniture_bench_dataset_lerobot, Apache-2.0,
a Franka at the same table; the parts are the makers' own meshes (MIT, models/furniture_bench/LICENSE).

The steps build on each other: right door, left door (sleeve 10 mm inside with a slit, rod 6.2); then the cabinet, 131 g and 160 mm high, is stood up by its neck,
while the doors hang on their rods with nothing that keeps them from sliding out; at last the top board (120 x 57.5 x 30 mm) goes over the neck and is turned down, two turns of thread, 9.4 mm a turn, gripped by its long sides, with new grips. The light cabinet turns along or tips when it is pushed from the side.
Measured: places of cabinet and doors from the tags in the wrist film and the recorded hand (left over: about a pixel; the front film with the outlines drawn in fits; the cabinet along the rods to 3 mm), the top board from the front film. The table's top is 14.8 mm
below the arm's foot. Sizes are the meshes': sleeve slit 6 mm, so 1.9 mm of play all round the rod; doors 124 x 54 x 12.5 mm, handle 27.5 x 7.5 mm and 17.5 high; 1.2 mm between the shut doors. Weights: the makers' slicer, 131, 30, 30 and 60 g.
Guesses: the room but for the green cloth, the light, friction of printed plastic.
Hidden: neck and hole under the board; whether the thread has caught.
STAND-IN: the thread is the makers' (round ridges of 2.19 mm, measured from their meshes), but computed for neck and hole only (engine/threads.py), as for the lamp of the same makers; friction of printed plastic is that of all plastic here. Tight, the board stands some 15 degrees off square (in the film square).
Path: the recorded one for the doors, our own for the rest, 52 s. Where the light cabinet comes to stand differs by some 9 mm and 5 degrees from try to try: one has to look before the top goes on.
"""
from math import pi, sqrt

import numpy as np

from engine import threads
from engine.compile import frame, mat_quat
from engine.materials import loose

ROD, HIGH = .0495, .05125                                # the rods' axes in the cabinet's frame: y = +-ROD, z = HIGH
SLEEVE = dict(right_door=.0245, left_door=-.0245)        # the sleeves' axes in the doors' frame: x; z = .00625
MIDDLE = .036875                                         # half way along a door: y = -MIDDLE
SHUT = .0006                                             # a door's middle lies there (x of the cabinet) when it touches the wall at the far end
UP, BACK = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]), np.array([[0, 1., 0], [0, 0, -1], [-1, 0, 0]])   # makers' axes to those of drawer_cabinet and of the cabinet lying as measured
TO_FB, FB = UP @ BACK.T, np.array([0, 0, .0725])-UP @ BACK.T @ [0, 0, .02875]                              # the lying cabinet's frame seen from drawer_cabinet
SHOULDER = .135

scene = dict(
    title='Put the white cabinet together: both loose doors on its rods and shut, the cabinet standing upright, and its top board screwed all the way down on it', task='cabinet_put_together', exposure=1.5, clearance=1.9, metric_contacts=True,
    objects=[
        dict(name='bench', model='black_bench', at=[0, 0, 0]),
        dict(name='front_rail', model=('wide_rail', dict(length=.41)), at=[.661, -.02, 0], yaw=90),
        dict(name='right_rail', model=('wide_rail', dict(length=.15)), at=[.5752, .1555, 0]),
        dict(name='left_rail', model=('wide_rail', dict(length=.15)), at=[.5752, -.215, 0]),
        dict(name='cabinet', model='drawer_cabinet', at=[.5776, .0787, .0001], yaw=.2, **loose('plastic', .131)),
        dict(name='right_door', model='door_right', at=[.3757, .1702, .0001], yaw=90., **loose('plastic', .0302)),
        dict(name='left_door', model='door_left', at=[.3783, .0980, .0001], yaw=89.7, **loose('plastic', .0302)),
        dict(name='top', model='cabinet_top', at=[.4095, -.1798, .0001], **loose('plastic', .0603)),
        dict(name='booth', model='green_booth', at=[0, 0, 0]),
    ],
    views=[dict(eye=(1.0914, -.0748, .2262), target=(.609, -.023, .106), fov=52), dict(eye=(.62, -.55, .45), target=(.55, 0, .05), fov=45)],
)
for o in scene['objects']:
    if o['name'] == 'cabinet':
        R, t = frame(o)
        A = R @ TO_FB.T
        del o['yaw']
        o.update(quat=mat_quat(A).tolist(), at=(t-A @ FB).tolist(), **threads.seat(.015, 1.5e5))
    if o['name'] == 'top':
        o.update(thread_mu=o['friction'])


def door(r, name):
    """Where a door is, seen from the cabinet: (side of the rod in its sleeve or 0, mm still open, tilt against lying shut in degrees). Turned end for end a door fits the other rod: allowed."""
    (R, t), (A, a) = r.frame(name), r.frame('cabinet')
    Rb, tb = A @ TO_FB, a+A @ FB
    x, y, z = (t+R @ [SLEEVE[name], -MIDDLE, .00625]-tb) @ Rb
    side = int(np.sign(y))
    on = np.hypot(y-side*ROD, z-HIGH) < .0025 and np.degrees(np.arccos(min(abs((Rb.T @ R)[0, 1]), 1))) < 5
    return side if on else 0, 1e3*(SHUT-x), np.degrees(np.arccos(np.clip((Rb.T @ R)[2, 2], -1, 1)))


def success(r):
    (R, t), (A, p) = r.frame('cabinet'), r.frame('top')
    hole = R.T @ (p+A @ [.000125, .001, 0]-t)-[0, 0, SHOULDER]     # the hole's axis on the board's underside, from the thread's axis on the shoulder
    lean = np.degrees(np.arccos(np.clip((R.T @ A)[2, 2], -1, 1)))
    a, b = door(r, 'right_door'), door(r, 'left_door')
    return dict(standing=R[2, 2] > .99, doors_on_rods={a[0], b[0]} == {1, -1}, doors_shut=max(a[1], b[1]) < 5 and max(a[2], b[2]) < 12,
                screwed_down=-.0008 < hole[2] < .0015 and lean < 1.5, centred=np.hypot(*hole[:2]) < .002,
                still=max(r.speed(n) for n in ('cabinet', 'top', *SLEEVE)) < .025, let_go=np.linalg.norm(r.points('top', 'hand'), axis=1).min() > .01,
                gap_mm=1e3*hole[2], lean=lean, open_mm=max(a[1], b[1]), door_tilt=max(a[2], b[2]))
