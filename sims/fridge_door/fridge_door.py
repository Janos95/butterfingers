"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0152/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9488.920,9507.440 | 9488.920–9507.440 s | Licence: CC BY 4.0

Open and close the refrigerator door. Recording: hifi3_open_and_close_the_refrigerator_door.

The glove camera, fitted to the hand's path, gives the fridge's corners closed and open, the grip slot and the room. One finger goes into the slot in the
door's edge (5.2 s), the jaws close on the lip in front of it, draw the door open by 28 degrees and lead it back. In the recording the light cabinet itself
turned by 2 cm on the smooth floor while it was pulled; here it stands fixed, so the hinge line is the one that fits the hand's path best."""
import numpy as np

from math import cos, radians, sin

YAW = 85.2
CORNER = (0.0455, 0.2236)                                  # free front edge of the closed door


def spot(along, out):
    """A place on the floor, metres along the fridge's front from the door's free edge and in front of it."""
    a = radians(YAW)
    return [CORNER[0]+along*cos(a)+out*sin(a), CORNER[1]+along*sin(a)-out*cos(a), 0]


scene = dict(
    title='Open and close the refrigerator door', task='hifi3_open_and_close_the_refrigerator_door', exposure=1.9,
    objects=[
        dict(name='fridge', model='larder_fridge', at=spot(.2675, 0), yaw=YAW, joints={'door': dict(mass=7., damping=.6, friction=.5, mu=.4)}),
        dict(name='sofa', model=('striped_sofa', dict(depth=1.0)), at=[.93, 1.30, 0], yaw=6),
        dict(name='unit', model='white_unit', at=[3.750, 2.040, 0], yaw=0),
        dict(name='room', model=('loft', dict(x0=-1.7, x1=4.6, y0=-2.6, y1=2.5, h=2.9, floor='marble', left='white')), at=[0, 0, 0]),
        dict(name='partition', model='partition', at=[-.80, .24, 0]),
    ],
    views=[dict(eye=(1.75, -.75, 1.75), target=(.05, .40, .95), fov=56), dict(eye=(.75, -.55, 1.45), target=(.05, .35, 1.02), fov=54)],
)


def success(r):
    q = [r.angle('fridge/door', k) for k in range(0, len(r.states), 5)]
    return dict(hand_clear=np.linalg.norm(r.points('fridge/door')-r.frame('hand')[1], axis=1).min() > .05,
                opened=max(q) > 25, closed=q[-1] < 2, still=abs(q[-1]-r.angle('fridge/door', -50)) < .3, released=r.distance('hand', 'fridge/door') > .15, widest=max(q), door_deg=q[-1])
