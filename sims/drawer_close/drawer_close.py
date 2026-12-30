"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0159/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10748.760,10762.680 | 10748.760–10762.680 s | Licence: CC BY 4.0

Push the drawer of a washbasin cabinet shut, right hand. Recording: hifi3_close_the_drawer.

The jaws stand open around the T-knob without gripping it, and their tips push the drawer's face from 9.0 to 10.0 s. The jaws'
gap next to the knob gives its width, the hand's path the 14 cm the drawer stands open, and the wrist camera the sizes of the
cabinet. The cabinet's height above the floor is a guess: only its upper half is seen while the hand is close.
"""
import numpy as np

YAW, FACE, OPEN = -1., (-.0080, .347), .138               # the drawer's face when closed, below its knob


def at(x, y, z=0.):
    """A place given in the cabinet's own frame."""
    a = np.radians(YAW)
    return [FACE[0]+x*np.cos(a)-y*np.sin(a), FACE[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Close the drawer', task='hifi3_close_the_drawer', exposure=1.6,
    objects=[
        dict(name='vanity', model='shaker_vanity', at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=2.2, damping=5, friction=2., mu=.5, q0=OPEN)}),
        dict(name='tub', model='bathtub', at=at(.68, -.30), yaw=YAW),
        dict(name='room', model='bathroom', at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=at(.55, -.85, 1.15), target=at(-.02, .05, .55), fov=62), dict(eye=at(-.62, -.52, .85), target=at(.0, -.02, .55), fov=58)],
)


def success(r):
    travel = [r.angle('vanity/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('vanity/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                was_open=r.angle('vanity/drawer', 0) > .10, shut=travel[-1] < .005, still=np.ptp(travel) < .002, released=r.distance('hand', 'vanity/drawer') > .20,
                left_open_m=travel[-1])
