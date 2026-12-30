"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0252/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10424.080,10435.120 | 10424.080–10435.120 s | Licence: CC BY 4.0

Take the tofu out of the refrigerator. Recording: hifi3_take_the_tofu_out_of_the_refrigerator.

The dish stands on the upper glass shelf and reaches out over its front bar. The jaws close on its near side from 5 to 6.5 s and draw it out.
Refrigerator, dish and the things around it were measured in the wrist video, its camera fitted to the recorded hand path. z = 0 lies 0.74 m above the floor.
"""
import numpy as np

YAW, TOP = -28.9, .103                                   # upper side of the shelf
FLOOR = -.74


def at(x, y, z=FLOOR):                                   # a place given in the refrigerator's frame
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [.1173+c*x-s*y, .3262+s*x+c*y, z]


DISH = -.079, .070

scene = dict(
    title='Take the dish with the tofu out of the refrigerator and hold it up', task='hifi3_take_the_tofu_out_of_the_refrigerator', exposure=.6,
    objects=[
        dict(name='dish', model=('coupe_plate', dict(r=.074, height=.024)), at=at(*DISH, TOP+.0002), mass=.130, friction=.5),
        dict(name='tofu', model='tofu', at=at(*DISH, TOP+.0063), yaw=20, mass=.070, friction=.5),
        dict(name='fridge', model=('display_fridge', dict(angle=205.)), at=at(0, 0), yaw=YAW),
        dict(name='water', model=('water_bottle', dict(r=.029, height=.205, label=(.80, .84, .84))), at=at(-.105, .176, TOP+.0003)),
        dict(name='melon_plate', model=('coupe_plate', dict(r=.064, height=.018)), at=at(.040, .185, TOP+.0003)),
        dict(name='melon', model='melon_slice', at=at(.040, .185, TOP+.0064), yaw=-10),
        dict(name='cola', model=('small_cola', dict(height=.215, r=.034)), at=at(.138, .105, TOP+.0003)),
        dict(name='jar_a', model=('food_jar', dict(rgb=(.72, .42, .16))), at=at(-.02, .10, -.0597)),
        dict(name='jar_b', model=('food_jar', dict(rgb=(.30, .48, .30))), at=at(.045, .10, -.0597)),
        dict(name='jar_c', model=('food_jar', dict(rgb=(.62, .60, .55))), at=at(.105, .095, -.0597)),
        dict(name='bun_plate', model=('coupe_plate', dict(r=.064, height=.018)), at=at(.063, .110, -.1777)),
        dict(name='bun', model=('potato', dict(flat=.002)), at=at(.063, .110, -.1715)),
        dict(name='sofa', model='striped_sofa', at=at(2.0, -.42), yaw=YAW),
        dict(name='room', model=('storage_hall', dict(x0=-.54, x1=3.3, y0=-2.7, y1=.50, h=2.25, floor='concrete')), at=at(0, 0, 0), yaw=YAW),
    ],
    views=[dict(eye=(-.46, -.50, .62), target=(.10, .36, .10), fov=56), dict(eye=(-.22, -.06, .42), target=(.09, .40, .10), fov=52)],
)


def success(r):
    p, b = r.points('dish', 'fridge'), r.points('tofu', 'dish')              # it may slide as far as the rim, 74 mm from the middle
    return dict(outside=p[:, 1].max() < 0, lifted=p[:, 2].min() > .92, level=r.tilt('dish') < 20, tofu_on_dish=np.hypot(*b[:, :2].mean(0)) < .060 and b[:, 2].min() > .002,
                in_hand=r.distance('hand', 'dish') < .10, still=r.speed('tofu') < .10)
