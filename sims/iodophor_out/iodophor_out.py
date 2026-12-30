"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0174/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=247.600,258.000 | 247.600–258.000 s | Licence: CC BY 4.0

Take the iodophor out of the storage box. Recording: hifi3_take_the_iodophor_out_of_the_storage_box.

The bottle stands in the open half of the box. The jaws close on its red cap at 6.3 s and lift it out. The bottle's size comes from the
other iodophor recording; its place and the table's height from its outline in the wrist video before and after the grasp.
The bottle stands 7 mm nearer to the hand than its outline says: only then do the fingertips reach around the cap as they do in the video.
"""
import numpy as np

scene = dict(
    title='Take the iodophor out of the storage box and hold it above the box', task='hifi3_take_the_iodophor_out_of_the_storage_box', exposure=1.15,
    objects=[
        dict(name='bottle', model='iodophor', at=[.0735, .3235, .0042], yaw=20, mass=.13, friction=.55),
        dict(name='box', model=('storage_box', dict(rgb=(.075, .082, .088))), at=[.0935, .2461, 0], yaw=9, mass=.62, friction=.5),
        dict(name='table', model=('oiled_table', dict(r=.29, legs='wood')), at=[.050, .390, 0]),
        dict(name='water', model=('water_bottle', dict(label=(.82, .12, .12), rgb=(.88, .91, .92))), at=[-.170, .430, 0]),
        dict(name='cards', model='card_stand', at=[.065, .620, 0], yaw=4),
        dict(name='chair', model='chair', at=[-.75, .95, -.74], yaw=200),
        dict(name='desk', model=('white_desk', dict(size=(1.4, .6))), at=[-.9, 2.3, 0], yaw=8),
        dict(name='rack', model='steel_rack', at=[1.55, .9, 0], yaw=-70),
        dict(name='rack2', model='steel_rack', at=[1.05, 2.3, 0], yaw=-70),
        dict(name='room', model=('storage_hall', dict(floor='concrete', left='windows', right='brick', x0=-2.4, x1=2.1, y0=-2.2, y1=3.2)), at=[0, 0, 0], yaw=20),
    ],
    views=[dict(eye=(-.28, -.08, .42), target=(.07, .34, .05), fov=54), dict(eye=(.44, -.02, .36), target=(.07, .34, .04), fov=54)],
)


def success(r):
    z = r.points('bottle')[:, 2]
    return dict(firm=np.ptp([r.local(r.frame('bottle', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                lifted=z.min() > r.points('box')[:, 2].max(), held=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() < .03, still_in_hand=r.speed('bottle') < .5,
                box_in_place=r.tilt('box') < 30 and np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .06, box_moved_mm=1e3*np.linalg.norm(r.track('box')[-1]-r.track('box')[0]))
