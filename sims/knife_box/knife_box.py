"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0152/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13357.720,13367.680 | 13357.720–13367.680 s | Licence: CC BY 4.0

Put the small knife into the storage box. Recording: hifi2_put_the_small_knife_into_the_storage_box.

The jaws come down over a utility knife that lies flat on the table, close on its yellow sides at 3.6 s, carry it over the open half of the
box and let go at 7.2 s with an opening only 2 mm wider than their grip. Knife, box and table were measured in the wrist video: the knife's
width follows from the jaws, its other sizes from the plane it lies in.
"""
import numpy as np

scene = dict(
    title='Put the small knife into the storage box', task='hifi2_put_the_small_knife_into_the_storage_box', exposure=1.15,
    objects=[
        dict(name='knife', model='utility_knife', at=[.0683, -.1069, 0], yaw=38.1, mass=.075, friction=.5),
        dict(name='box', model=('storage_box', dict(rgb=(.075, .082, .088))), at=[.0681, .2682, 0], yaw=139.5, mass=.62, friction=.5),
        dict(name='table', model='butter_table', at=[.0405, .0763, 0], yaw=-38),
        dict(name='flowers', model=('flower_pot', dict(r=.030, height=.030, blooms=16, bloom=.019, spread=.055, petal=(.60, .68, .88))), at=[-.118, -.032, 0]),
        dict(name='desk', model=('white_desk', dict(size=(1.2, .6))), at=[-1.15, 2.05, 0], yaw=10),
        dict(name='desk2', model='maple_table', at=[.294, 2.719, 0], yaw=-10),
        dict(name='chair', model='chair', at=[1.45, 2.15, -.74], yaw=150),
        dict(name='chair2', model='chair', at=[1.983, 1.617, -.74], yaw=120),
        dict(name='room', model=('storage_hall', dict(floor='planks', x0=-3.0, x1=2.7, y0=-2.2, y1=3.6)), at=[0, 0, 0], yaw=-10),
    ],
    views=[dict(eye=(.52, -.30, .44), target=(.02, .10, .02), fov=54), dict(eye=(.55, .42, .46), target=(.02, .12, .02), fov=54)],
)


def success(r):
    p = r.points('knife', 'box')
    return dict(in_box=np.abs(p[:, 0]).max() < .124 and p[:, 1].min() > 0 and p[:, 1].max() < .135 and p[:, 2].max() < .066,
                lying=-.003 < p[:, 2].min() < .008, box_in_place=r.tilt('box') < 2 and np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .06,
                box_moved_mm=1e3*np.linalg.norm(r.track('box')[-1]-r.track('box')[0]), put_down=r.falls('knife') < 1.3, still=r.speed('knife') < .02 and r.speed('box') < .02,
                released=np.linalg.norm(r.points('knife')-r.frame('hand')[1], axis=1).min() > .10)
