"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0283/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17013.000,17022.960 | 17013.000–17022.960 s | Licence: CC BY 4.0

Take the plate with the noodles out of the open refrigerator. Recording: hifi3_take_the_food_out_of_the_open_refrigerator.

The plate stands on the grating and reaches out over its front bar; the jaws close there on its wide rim at 7 s, one from below, lift it and
draw it out. Refrigerator, grating and plate were fitted to clicks in the wrist video along the recorded hand path, to about 5 mm; it is the
refrigerator and the plate of bun_out_of_fridge. The noodles are one stiff heap; what else stands on the table comes from the head camera.
"""
import numpy as np

YAW, TOP = 5.6, .055+.210                                # TOP: the grating's upper side


def at(x, y, z=0.):                                      # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [.1212+c*x-s*y, .3777+s*x+c*y, z]


scene = dict(
    title='Take the plate with the food out of the refrigerator and hold it up', task='hifi3_take_the_food_out_of_the_open_refrigerator', exposure=.8,
    objects=[
        dict(name='plate', model=('wide_rim_plate', dict(r=.078, rim=.031, height=.0165)), at=at(-.035, .088, TOP+.0002), mass=.17, friction=.5),
        dict(name='noodles', model=('noodles', dict(r=.038, height=.015)), at=at(-.035, .088, TOP+.0092), yaw=30, mass=.045, friction=.7),
        dict(name='fridge', model=('bar_fridge', dict(angle=128.)), at=at(0, 0), yaw=YAW),
        dict(name='table', model=('bow_table', dict(width=.86, depth=.62, bow=(.004, .004), finish='oak')), at=[.150, .520, 0], yaw=17),
        dict(name='flowers', model='vase', at=[-.135, .245, 0], mass=.35),
        dict(name='bottle', model='small_cola', at=[-.150, .420, 0], mass=.30),
        dict(name='desk', model='white_desk', at=[-.353, 2.014, 0], yaw=10),
        dict(name='chair', model='chair', at=[-1.05, 1.35, -.74], yaw=120),
        dict(name='railing', model='railing', at=[1.35, 1.25, -.74], yaw=-15),
        dict(name='room', model='white_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.46, .66), target=(.10, .34, .27), fov=58), dict(eye=(-.14, -.12, .48), target=(.10, .42, .28), fov=56)],
)


def success(r):
    p, b = r.points('plate', 'fridge'), r.points('noodles', 'plate')
    return dict(firm=np.ptp([r.local(r.frame('plate', i)[1], 'hand', i) for i in range(-50, 0)], axis=0).max() < .005,
                others_stay=all(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .06 and abs(r.tilt(n)-r.tilt(n, 0)) < 30 for n in ('flowers', 'bottle')),
                outside=p[:, 1].max() < 0, lifted=p[:, 2].min() > .30, level=r.tilt('plate') < 15, noodles_on_plate=np.hypot(*b[:, :2].mean(0)) < .045 and b[:, 2].min() > .002,
                in_hand=r.distance('hand', 'plate') < .10, still=r.speed('noodles') < .10, rest_stands=r.tilt('flowers') < 30 and r.tilt('bottle') < 30)
