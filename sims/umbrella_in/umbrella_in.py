"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0190/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18171.960,18182.360 | 18171.960–18182.360 s | Licence: CC BY 4.0

Slip the umbrella into the desk drawer. Recording: hifi_slip_the_umbrella_into_the_desk_drawer.

The hand holds a compact folded umbrella by the wrapped cloth beside its strap (gap 62 mm, constant), handle to the left. The jaws let go by opening only 1.4 mm, so the bundle must be between 61.7 and 63.1 mm wide there. The hand lowers it into the open drawer
of a white desk, along the drawer's front, opens from 6.2 s on the drawer's floor and leaves. The umbrella is one stiff body. Desk, drawer and umbrella
were fitted to the wrist video, to 1-2 cm.
"""
from math import cos, radians, sin

import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

WAIST, GRIP, LENGTH = .0299, .122, .232                  # the umbrella: its wrapped cloth is 62.3 mm wide at the pads; where the jaws hold it, from the handle; how long it is
TIP_UP, DEEP = 15., .006                                 # its slope in the hand; how far its axis lies behind the middle of the pads
YAW, CORNER, FLOOR, WIDTH = -10., (-.0013, -.0169), -.304, .405        # the desk; left upper corner of the drawer's front; heights from the desk's top
hand = np.load(SIMS/'umbrella_in/umbrella_in.npz')['initial_hand']
R, a = quat_mat(hand[3:7]), radians(TIP_UP)
axis, flat = np.array([0, -cos(a), sin(a)]), np.array([1., 0, 0])
turn = R @ np.stack([axis, flat, np.cross(axis, flat)], 1)
spot = hand[:3]+R @ [0, 0, DEEP]-turn[:, 0]*GRIP


def at(x, y, z=0.):
    """A place in the frame of the desk: x along its front, z above its top."""
    b = radians(YAW)
    return [CORNER[0]+x*cos(b)-y*sin(b), CORNER[1]+x*sin(b)+y*cos(b), z]


scene = dict(
    title='Slip the umbrella into the desk drawer without dropping it', task='hifi_slip_the_umbrella_into_the_desk_drawer', exposure=1.1, holding=2*WAIST+.0014,
    objects=[
        dict(name='umbrella', model=('folded_umbrella', dict(waist=WAIST, grip=GRIP, length=LENGTH, belly=.038)), at=spot.tolist(), quat=mat_quat(turn).tolist(), mass=.32, friction=.6),
        dict(name='desk', model=('open_drawer_desk', dict(top=.195, pale=False)), at=at(0, 0), yaw=YAW),
        dict(name='flowers', model='rose_vase', at=at(.72, .56, .0003)),
        dict(name='cabinet', model=('cabinet', dict(size=(.45, .45, 1.55))), at=at(-.62, .42, -.735), yaw=YAW),
        dict(name='chair', model='padded_chair', at=at(-.95, -.55, -.735), yaw=60),
        dict(name='room', model='brick_office', at=at(0, .20), yaw=YAW),
    ],
    views=[dict(eye=(.62, -.62, .45), target=(.18, .06, -.14), fov=55), dict(eye=(-.42, -.50, .40), target=(.20, .06, -.14), fov=52)],
)


def success(r):
    p = r.points('umbrella', 'desk')
    return dict(set_down=r.falls('umbrella') < 1.3,
                in_drawer=bool(p[:, 0].min() > 0 and p[:, 0].max() < WIDTH and p[:, 1].min() > .017 and p[:, 1].max() < .42 and p[:, 2].max() < -.169),
                on_its_floor=abs(p[:, 2].min()-FLOOR) < .003, still=r.speed('umbrella') < .02, released=r.points('umbrella', 'hand')[:, 2].max() < -.02)
