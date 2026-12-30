"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0190/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=1216.800,1227.520 | 1216.800–1227.520 s | Licence: CC BY 4.0

Open the glazed door of the desk's hutch by its knob. Recording: hifi_open_the_storage_cabinet_door_on_the_computer_desk.

A circle through the hand's path while it draws the knob (4.4 to 7.0 s, 1.7 mm rms) gives the hinge line; the glove camera, fitted to the path, gives the
hutch's width, bays and height. The jaws close on the brass knob at 4.2 s, lead it round by 90 degrees, rolling about it, and let go at 7.3 s.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path hutch_open; tools.retarget would overwrite it). The sim had none before: the arm could not follow the recorded path from anywhere.
The jaws close on the same knob, one above the other, the fingers level and leaned 30 degrees away from the hinge, lead the door 85 degrees round, turning with it, and let go. The arm stands on a pedestal on the floor, left of the hutch.
`ready --physics` is DOUBTFUL, "start 27/32 with the hand off by 5 mm": the knob is small.
"""
import numpy as np

from math import cos, radians, sin

YAW, HINGE = 6.5, (-.1125, .4915)


def spot(x, y, z=0):
    """A place given in the frame of the hutch: x along its front, y towards the wall."""
    a = radians(YAW)
    return [HINGE[0]+x*cos(a)-y*sin(a), HINGE[1]+x*sin(a)+y*cos(a), z]


scene = dict(
    title='Open the cabinet on the desk at least 70 degrees', task='hifi_open_the_storage_cabinet_door_on_the_computer_desk', exposure=1.2, floor=0.,
    objects=[
        dict(name='hutch', model=('glazed_hutch', dict(clutter=False)), at=spot(0, 0), yaw=YAW, joints={'door': dict(mass=1.7, damping=.05, friction=.10, mu=.5)}),
        dict(name='room', model=('loft', dict(x0=-3.2, x1=1.10, y0=-2.8, y1=.262, h=2.45, floor='grey', back='brick', left='white')), at=spot(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(.75, -.65, 1.95), target=(.05, .42, 1.42), fov=56), dict(eye=(.45, -.05, 1.75), target=(.0, .45, 1.52), fov=60)],
)


def success(r):
    q = r.angle('hutch/door')
    return dict(hand_clear=np.linalg.norm(r.points('hutch/door')-r.frame('hand')[1], axis=1).min() > .05,
                open=q > 70, still=abs(q-r.angle('hutch/door', -50)) < 1, released=r.distance('hand', 'hutch/door') > .08, door_deg=q)
