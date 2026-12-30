"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0174/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4555.920,4567.280 | 4555.920–4567.280 s | Licence: CC BY 4.0

Take the steamed bun out of the refrigerator. Recording: hifi3_take_the_steamed_bun_out_of_the_refrigerator.

The plate stands on the grating and reaches out over its front. The jaws close on that part of the rim from 6 to 7.2 s, one from below, lift the plate and draw it out.
Refrigerator, plate and bun were measured in the wrist video, its camera fitted to the recorded hand path.
"""
import numpy as np

YAW, TOP = -14.7, .055+.213                              # the grating's upper side


def at(x, y, z=0.):                                      # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [.1490+c*x-s*y, .2365+s*x+c*y, z]


scene = dict(
    title='Take the plate with the steamed bun out of the refrigerator and hold it up', task='hifi3_take_the_steamed_bun_out_of_the_refrigerator', exposure=.6,
    objects=[
        dict(name='plate', model=('wide_rim_plate', dict(r=.078, rim=.031, height=.0165)), at=at(-.032, .069, TOP+.0002), mass=.17, friction=.5),
        dict(name='bun', model=('steamed_bun', dict(size=(.066, .062, .045))), at=at(-.032, .069, TOP+.0050), yaw=25, mass=.060, friction=.7),
        dict(name='fridge', model=('bar_fridge', dict(angle=132., shelf=.213)), at=at(0, 0), yaw=YAW),
        dict(name='table', model='gingham_table', at=at(0, .12), yaw=YAW),
        dict(name='chair', model='chair', at=at(-.98, .05, -.74), yaw=150),
        dict(name='cabinet', model=('white_desk', dict(size=(.50, .45))), at=at(.86, .30), yaw=YAW),
        dict(name='room', model=('brick_corner', dict(x0=-1.9, y1=.66, x1=2.4)), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.42, -.46, .66), target=(.14, .30, .27), fov=58), dict(eye=(-.10, -.16, .48), target=(.16, .32, .28), fov=56)],
)


def success(r):
    p, b = r.points('plate', 'fridge'), r.points('bun', 'plate')
    return dict(firm=np.ptp([r.local(r.frame('plate', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                outside=p[:, 1].max() < 0, lifted=p[:, 2].min() > .30, level=r.tilt('plate') < 15, bun_on_plate=np.hypot(*b[:, :2].mean(0)) < .045 and b[:, 2].min() > .002,
                in_hand=r.distance('hand', 'plate') < .10, still=r.speed('bun') < .10)
