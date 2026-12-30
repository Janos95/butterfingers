"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0085/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13322.080,13336.440 | 13322.080–13336.440 s | Licence: CC BY 4.0

Pull open the wide drawer of a white study desk, right hand. Recording: hifi_open_the_drawer_of_the_desk.

The jaws close on the flared brass knob at 7.2 s, pull it 24 cm from 8.0 to 10.6 s and let go at 12.0 s. Heights and widths of the desk
were measured with the wrist camera, calibrated on corners of the furniture while the hand moves; they are good to about 5 mm.
The width of the knob follows from the jaws' gap, its length from its shape in the picture.
"""
import numpy as np

YAW, KNOB = -7.5, (.1520, .1430)                         # where the knob meets the drawer


def at(x, y, z=0.):
    """A place given in the desk's own frame."""
    a, y = np.radians(YAW), y+.015
    return [KNOB[0]+x*np.cos(a)-y*np.sin(a), KNOB[1]+x*np.sin(a)+y*np.cos(a), z]


scene = dict(
    title='Open the drawer of the desk at least 18 cm', task='hifi_open_the_drawer_of_the_desk', exposure=1.1,
    objects=[
        dict(name='desk', model='study_desk', at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=2.6, damping=5, friction=2., mu=.6)}),
        dict(name='dresser', model='dressing_table', at=at(1.205, .585), yaw=YAW),
        dict(name='carton', model='packed_carton', at=at(-.684, .225), yaw=YAW),
        dict(name='robot_1', model='delivery_robot', at=at(-1.17, -.27), yaw=YAW-3),
        dict(name='robot_2', model='delivery_robot', at=at(-1.17, .235), yaw=YAW+2),
        dict(name='chair', model='chair', at=at(.85, -.62), yaw=YAW+205),
        dict(name='railing', model=('railing', dict(length=4.4)), at=at(-3.3, 2.0, 2.6205), yaw=YAW),
        dict(name='hall', model='hall', at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=at(.02, -.75, 1.75), target=at(-.10, .16, .72), fov=74), dict(eye=at(.72, -.66, 1.05), target=at(-.05, -.02, .66), fov=58)],
)


def success(r):
    travel = [r.angle('desk/drawer', i) for i in range(-50, 0)]
    return dict(hand_clear=np.linalg.norm(r.points('desk/drawer')-r.frame('hand')[1], axis=1).min() > .05,
                open=travel[-1] > .18, still=np.ptp(travel) < .002, released=r.distance('hand', 'desk/drawer') > .30, travel_m=travel[-1])
