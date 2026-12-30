"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0286/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12020.480,12034.440 | 12020.480–12034.440 s | Licence: CC BY 4.0

Raise the handle of the fallen dustpan until it stands upright. Scene after the recording hifi4_stand_the_fallen_dustpan_upright__0286_825, right hand.

A green lobby dustpan lies on the floor before two wooden steps, its pan flat, its steel pole fallen over. The jaws close round the pole 36 cm from the swivel, swing it up by 90 degrees while the pan stays
where it is, and let go. A stop holds the pole at 94 degrees.
The demonstration is scripted. In the recording the hand does the same (grip at 6.0 to 7.2 s, 90 degrees, open at 9.8 s), but floor and swivel are known to 2 to 3 cm only and the pole is 2 cm thick:
replayed, the jaws push it aside. The script comes down on the pole and leads it round the swivel, turning along with it, the hand leaning 18 degrees to the pole's end:
a hand that turns by less pulls the pan along.
Swivel and radius: a circle through the recorded hand's path (7.0 to 9.6 s, 1 to 2 cm). The pole is 18 to 19 mm thick between the jaws. The pan's size and the steps from the head video, a fisheye: to 3 cm.
A guess: how heavy the swivel goes, the steps' height, the room.
"""
import numpy as np

from engine.materials import hinge, loose
from tools.run import path

FLOOR = -.721
scene = dict(
    title='Raise the handle of the fallen dustpan until it stands upright, and leave the pan where it lies', task='hifi4_stand_the_fallen_dustpan_upright__0286_825', exposure=1.,
    objects=[
        dict(name='dustpan', model='swivel_dustpan', at=[-.200, -.036, FLOOR+.0002], yaw=-4.5, **loose('plastic', .45), joints={'pole': hinge(.22, .37)}),
        dict(name='steps', model=('wood_steps', dict(width=1.5, depth=.60, height=.20)), at=[.725, -.099, FLOOR+.0002], yaw=-22),
        dict(name='lockers', model=('block', dict(size=(.45, 1.0, 1.25), rgb=(.70, .76, .77))), at=[-1.25, .55, FLOOR+.0002], yaw=-22),
        dict(name='room', model=('storage_hall', dict(floor='epoxy', x0=-2.2, x1=2.6, y0=-2.6, y1=2.6, back='windows', right='plain')), at=[0, 0, FLOOR+.74]),
    ],
    views=[dict(eye=(.75, -1.05, .30), target=(-.05, .05, -.52), fov=48), dict(eye=(-.95, -.95, .30), target=(-.05, .05, -.52), fov=48)],
)


def demo():
    a, up, far = np.radians(-4.5), np.array([0, 0, 1.]), .36
    u, foot = np.array([np.cos(a), np.sin(a), 0]), np.array([-.200, -.036, FLOOR+.040])
    side = np.cross(up, u)

    def at(pole, back=0.):                               # the pads round the pole, which stands at this angle; back: m away from it, against the fingers
        t, q = np.radians(pole), np.radians(pole-18)
        z = up*np.cos(q)-u*np.sin(q)                     # columns: across the jaws, up, against the fingers
        return foot+far*(u*np.cos(t)+up*np.sin(t))+back*z, np.column_stack([side, np.cross(z, side), z])
    swing = [(3.6+3.2*k/12, *at(-3+94*k/12), .0175) for k in range(13)]
    return path([(0, *at(-3, .28), .050), (1.6, *at(-3, .10), .050), (2.7, *at(-3), .050), (3.2, *at(-3), .0175), *swing, (7.1, *at(91), .0175), (7.6, *at(91), .050), (8.8, *at(91, .16), .050), (9.6, *at(91, .16), .050)])


def success(r):
    q = [r.angle('dustpan/pole', i) for i in range(-50, 0)]
    return dict(upright=q[-1] > 86, still=np.ptp(q) < 1.5, pan_flat=r.tilt('dustpan') < 4, pan_stays=np.linalg.norm(r.track('dustpan')[-1]-r.track('dustpan')[0]) < .12,
                released=np.linalg.norm(r.points('dustpan/pole')-r.frame('hand')[1], axis=1).min() > .05, pole_deg=q[-1])
