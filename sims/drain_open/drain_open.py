"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0270/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4396.560,4412.000 | 4396.560–4412.000 s | Licence: CC BY 4.0

Open the pop-up drain of a bathtub.
Recording: hifi3_open_the_bathtub_drain.
The closed tips press the cap down (9 s) until its catch lets go, then the spring lifts it as the hand goes up (10.5 s) and it stays open.
The drain's place and size were seen by the glove
camera; how far the cap goes down (5 mm) and comes up (11 mm) follows from the tips' path.
Here the catch is a sprung lever over a collar on the cap's stem, below the tub's bottom, that is only held by friction."""
import numpy as np

SPOT, YAW = np.array([-.0215, .0950]), 53.               # of the drain; of the tub
FLOOR = .100                                             # height of the tub's bottom
pin = SPOT+.0093*np.array([np.cos(np.radians(YAW)), np.sin(np.radians(YAW))])

scene = dict(
    title='Open the bathtub drain', task='hifi3_open_the_bathtub_drain', exposure=-.5,
    objects=[
        dict(name='drain', model='pop_drain', at=[*SPOT.tolist(), FLOOR], yaw=YAW, joints={'cap': dict(mass=.06, damping=.6, friction=.05, mu=.5)}),
        dict(name='catch', model='drain_catch', at=[*pin.tolist(), FLOOR-.0568], yaw=YAW, joints={'lever': dict(mass=.010, damping=2e-5, friction=0., mu=.5, stiffness=.008, rest=.5)}),
        dict(name='tub', model='white_tub', at=[*SPOT.tolist(), 0], yaw=YAW),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-3.0, y1=.62, floor='marble', back='windows', left='white')), at=[*SPOT.tolist(), 0], yaw=YAW-90),
    ],
    views=[dict(eye=(.12, -.30, .62), target=(-.02, .10, .11), fov=48), dict(eye=(-.95, -.55, 1.15), target=(-.02, .10, .20), fov=52)],
)


def success(r):
    q = 1e3*r.states[:, r.index('drain/cap'), 13]
    return dict(shut_until_pressed=q[:q.argmin()+1].max() < 1., pressed=q.min() < -2., open=q[-1] > 9., stays=abs(q[-1]-q[-50]) < .3, released=r.distance('hand', 'drain/cap') > .10, lowest_mm=q.min(), open_mm=q[-1])
