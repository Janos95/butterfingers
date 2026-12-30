"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0141/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12288.720,12304.280 | 12288.720–12304.280 s | Licence: CC BY 4.0

Pick up the dustpan and put it down again. Recording: hifi3_pick_up_and_put_down_the_dustpan.

z = 0 is the floor here. A dustpan with a standing pole; front edge, label, pole and grip were clicked in five head and six wrist frames
(2 pixels rms). Its pan is 21 cm wide, the grip sits 46 cm above the floor.
The recorded grip reaches 8 cm beyond the pole and 3 cm higher; the glove has room for that behind its pads, our jaws have not. The jaws close on the flat collar under the grip at 5.9 s,
lift the pan 48 cm and stand it on the floor again 15 cm further on (12.2 s).
"""
import numpy as np

FLOOR = .74          # rooms and furniture have their floor at -.74

scene = dict(
    title='Pick up the dustpan and put it down again', task='hifi3_pick_up_and_put_down_the_dustpan', exposure=1.3,
    floor=0,                                             # z = 0 is the floor here, so the arm's pedestal may stand on it
    back=.022,                                           # the pole goes up 61 mm between the glove's fingers; the Franka's palm stood 20 mm deep in it. It is as thick all along
    objects=[
        dict(name='dustpan', model='lobby_dustpan', at=[-.020, .3775, .0002], yaw=-158.8, mass=.35, friction=.6),
        dict(name='table', model=('oak_table', dict(width=.89, side=.44, bulge=.10)), at=[-.48, .73, FLOOR], yaw=13),
        dict(name='railing', model=('railing', dict(length=4.2)), at=[.72, .95, .002], yaw=-72),
        dict(name='bin', model=('bin', dict(r=.10, height=.24)), at=[.50, .02, .001]),
        dict(name='chair', model='chair', at=[-1.15, 1.35, .002], yaw=60),
        dict(name='desk', model=('white_desk', dict(size=(1.2, .60))), at=[-1.45, -.25, FLOOR+.001], yaw=80),
        dict(name='room', model=('storage_hall', dict(x0=-3.0, x1=2.6, y0=-2.4, y1=3.4, floor='planks', back='glass', right='windows')), at=[0, 0, FLOOR]),
    ],
    views=[dict(eye=(.05, -.85, .95), target=(.03, .27, .30), fov=50), dict(eye=(-.85, -.35, .75), target=(.03, .27, .28), fov=50)],
)


def success(r):
    z = r.track('dustpan')[:, 2]
    return dict(hand_clear=np.linalg.norm(r.points('dustpan')-r.frame('hand')[1], axis=1).min() > .05,
                lifted=z.max()-z[0] > .04, on_the_floor=abs(r.points('dustpan')[:, 2].min()) < .003, upright=r.tilt('dustpan') < 3, put_down=r.falls('dustpan') < 1., still=r.speed('dustpan') < .02,
                released=r.distance('hand', 'dustpan') > .10)
