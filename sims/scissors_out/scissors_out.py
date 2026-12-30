"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0107/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=11456.680,11469.400 | 11456.680–11469.400 s | Licence: CC BY 4.0

Take the scissors out of the storage box. Recording: hifi2_take_the_scissors_out_of_the_storage_box.

The scissors lie in the open drawer of a narrow box. The fingertips come down into the two finger loops, squeeze the inner bars together
from 7.4 to 8.4 s and lift the scissors out. Box, scissors and table were triangulated with the wrist camera, fitted to the hand path.
They lie 2 mm nearer to the hand than their outline says, so that the fingertips reach the front of the loops as in the video, and those of the
glove-shaped hand as well.
"""
import numpy as np

scene = dict(
    title='Take the scissors out of the storage box', task='hifi2_take_the_scissors_out_of_the_storage_box', exposure=1.15,
    objects=[
        dict(name='scissors', model='scissors', at=[.1666, .3709, .0097], yaw=-4, mass=.032, friction=.5),
        dict(name='box', model='drawer_box', at=[.156, .460, 0], yaw=-5., mass=.55, friction=.5),
        dict(name='table', model=('oiled_table', dict(r=.29, legs='wood')), at=[.155, .385, 0]),
        dict(name='carton', model=('block', dict(size=(.12, .085, .022), rgb=(.92, .93, .93))), at=[.360, .355, .011], yaw=-8),
        dict(name='chair', model='chair', at=[1.05, .55, -.74], yaw=65),
        dict(name='chair2', model='chair', at=[-.550, 3.224, -.74], yaw=170),
        dict(name='rack', model='steel_rack', at=[2.1, 1.6, 0], yaw=-100),
        dict(name='room', model=('storage_hall', dict(floor='concrete', left='brick', back='windows', x0=-2.2, x1=2.6, y1=3.6, y0=-2.2)), at=[0, 0, 0], yaw=6),
    ],
    views=[dict(eye=(-.22, .02, .42), target=(.16, .42, .03), fov=54), dict(eye=(.46, .06, .36), target=(.16, .42, .02), fov=54)],
)


def success(r):
    z = r.points('scissors')[:, 2]
    return dict(firm=np.ptp([r.local(r.frame('scissors', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                lifted=z.min() > r.points('box')[:, 2].max(), held=np.linalg.norm(r.points('scissors')-r.frame('hand')[1], axis=1).min() < .03, still_in_hand=r.speed('scissors') < .5,
                box_in_place=r.tilt('box') < 30 and np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .06, box_moved_mm=1e3*np.linalg.norm(r.track('box')[-1]-r.track('box')[0]))
