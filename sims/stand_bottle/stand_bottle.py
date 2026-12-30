"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0153/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3664.760,3674.800 | 3664.760–3674.800 s | Licence: CC BY 4.0

Stand the fallen pump bottle up. Recording: hifi_stand_the_fallen_bottle_upright, TABLE_Z .815.

The jaws hold the drop-shaped pump head end to end, between the back of its round and the nozzle's tip. The bottle turns in
them about the line between the two points and comes up as the hand lifts it."""
import numpy as np

from math import cos, radians, sin

YAW, CORNER = -32, (.111, -.037)


def spot(u, v, z=0.):
    """Place on the counter, u to the right and v to the back from its front right corner."""
    c, s = cos(radians(YAW)), sin(radians(YAW))
    return [CORNER[0]+c*u-s*v, CORNER[1]+s*u+c*v, z]


scene = dict(
    title='Stand the fallen bottle upright', task='hifi_stand_the_fallen_bottle_upright', exposure=1.5,
    objects=[
        dict(name='bottle', model='foam_soap', at=[.0042, .1086, .0232], quat=[0.56832, 0.42072, 0.42072, 0.56832], mass=.25, friction=.5),
        dict(name='counter', model='basin_counter', at=spot(0, 0), yaw=YAW),
        dict(name='pot', model='spatula_pot', at=spot(-.098, .415), yaw=20),
        dict(name='cup', model='green_cup', at=spot(-.047, .355), yaw=10),
        dict(name='towel', model='blue_towel', at=spot(-.49, .405, .0022), yaw=YAW-20),
        dict(name='sofa', model='striped_sofa', at=[1.7, 2.6, -.74], yaw=-70),
        dict(name='side', model='oak_round_table', at=[-1.6, 1.9, 0]),
        dict(name='chair', model='office_chair', at=[-.6, 3.4, -.74], yaw=160),
        dict(name='room', model=('loft', dict(x0=-3.4, x1=2.7, y0=-2.8, y1=4.6, floor='marble', back='windows', left='white')), at=[0, 0, -.74], yaw=-25),
    ],
    views=[dict(eye=(.55, -.38, .38), target=(.05, .12, .05), fov=55), dict(eye=(-.42, -.30, .34), target=(.05, .12, .05), fov=55)],
)


def success(r):
    return dict(hand_clear=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() > .05,
                upright=r.tilt('bottle') < 5, on_counter=abs(r.points('bottle')[:, 2].min()) < .003,
                put_down=r.falls('bottle') < 1., still=r.speed('bottle') < .02, released=r.distance('hand', 'bottle') > .05)
