"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0371/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=7249.880,7263.200 | 7249.880–7263.200 s | Licence: CC BY 4.0

Hang the TV power cord up neatly. Recording: hifi_hang_the_tv_power_cord_neatly. The floor is z = 0.

The hand picks the cord off the floor (3.5 s), carries it up the left side of the stand, over 1.36 m, and lets go
12 cm further right and 12 cm lower (10.1 s). So the cord ends up over something that sticks out between those two
places; the video does not show what holds it. Here it is a cable hook on the stand.
"""
import numpy as np

r = .0028
stand = np.array([.1205, .425])
inlet = np.array([stand[0]-.347, stand[1]+.091, .953])
# The cord hangs from the set in a catenary that reaches the floor just short of the hand, as the wrist video shows.
down = np.array([-.0536, .1235])-.0055*np.array([.784, .621])
run, a = np.linalg.norm(inlet[:2]-down), .155
way = (inlet[:2]-down)/run
hang = lambda s: [*(down+s*way), r+max(0, a*(np.cosh(s/a)-1))*(inlet[2]-r)/(a*(np.cosh(run/a)-1))]
floor = lambda s: [*(down-s*way), r]

scene = dict(
    title='Hang the TV power cord up neatly', task='hifi_hang_the_tv_power_cord_neatly', exposure=1.7,
    objects=[
        dict(name='plug', model='mains_plug', at=[*(down-.30*way), .0098], quat=[.3904, .5896, .3904, -.5896], mass=.035, friction=.6),
        dict(name='stand', model='tv_stand', at=[*stand, 0]),
        dict(name='bin', model='bin', at=[-.62, .80, 0]),
        dict(name='chair', model='chair', at=[1.35, .25, 0], yaw=120),
        dict(name='room', model=('room', dict(floor='marble', rack=False)), at=[.2, -.6, .74], yaw=-90),
    ],
    cables=[dict(name='cord', radius=r, density=.05, EI=3e-4, friction=.6, step=.014, rgb=(.045, .045, .05),
                 start=dict(to='world', at=(inlet+[0, 0, .004]).tolist(), dir=[0, 0, -1]), end=dict(to='plug', at=[0, 0, .046], dir=[0, 0, 1]),
                 points=[hang(s) for s in np.linspace(run, 0, 24)[1:]]+[floor(.08), floor(.16), floor(.22)])],
    views=[dict(eye=(-1.05, -1.05, 1.45), target=(.05, .35, .80), fov=62), dict(eye=(-.55, -.35, 1.50), target=(.10, .38, 1.15), fov=55)],
)


def success(r):
    x = r.nodes[-1, :, :3]
    top = x[x[:, 2].argmax()]
    hook = [stand[0]-.048, stand[1]-.08, 1.20]
    tops = np.array([y[y[:, 2].argmax()] for y in r.nodes[-50::7, :, :3]])       # for half a second: hanging, not flying past
    return dict(stays_there=np.hypot(*(tops[:, :2]-hook[:2]).T).max() < .08 and tops[:, 2].min() > hook[2], on_hook=np.hypot(top[0]-hook[0], top[1]-hook[1]) < .08 and top[2] > hook[2], off_the_floor=min(x[:, 2].min(), r.points('plug')[:, 2].min()) > .15,
                released=np.linalg.norm(x-r.states[-1, r.index('hand'), :3], axis=1).min() > .10, lowest_m=float(x[:, 2].min()))
