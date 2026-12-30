"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0317/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12767.400,12780.800 | 12767.400–12780.800 s | Licence: CC BY 4.0

Open the lid of the red box for fire extinguishers. Recording: hifi4_open_the_fire_extinguisher_cabinet_cover__0317_922, left hand, seconds 3.9 to 11.3.

The box stands on the floor before the wearer's feet; the hand takes the lid by its front edge and swings it back, where it falls open.
Hinge: the hand goes on a circle of 15 to 17 cm about one line, from 16 to 120 degrees, so the lid is 17 cm deep; box 31.5 x 16.5 cm from the head film. TABLE_Z .821. The lid stops at 165 degrees: after the
hand let go it lies back in the film (frames 300 and 325), seen from the head as long as it is deep, so 150 to 165 degrees. Box turned by 5 degrees.
The recorded hand presses up to 1.7 mm into the lid (the Franka .8 mm). A fist or an open hand may push the lid open as well: the text asks for no more.
Guesses: height of the box (16.8 cm), weight of the lid (0.55 kg), the room, the wooden table behind it, chair and trolley.
"""
import numpy as np

from engine.materials import hinge

YAW, FRONT = 5., (-.023, .019)                             # middle of the box's front edge
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    return [FRONT[0]+c*x-s*y, FRONT[1]+s*x+c*y, z]


scene = dict(
    title='Open the lid of the red box past the upright, at least 100 degrees', task='hifi4_open_the_fire_extinguisher_cabinet_cover__0317_922', exposure=.3, floor=0.,
    objects=[
        dict(name='box', model='red_extinguisher_box', at=at(0, 0), yaw=YAW, joints={'lid': hinge(mass=.55, width=.170)}),
        dict(name='table', model=('maple_table', {}), at=at(.20, .66, .74), yaw=YAW-8),
        dict(name='trolley', model=('open_shelf', dict(rows=2, cols=2)), at=at(-.75, 1.75), yaw=YAW+4),
        dict(name='chair', model=('shell_chair', dict(rgb=(.05, .055, .06))), at=at(1.25, .10), yaw=YAW-60),        # fixed: a loose one would lift the hand's waiting place above its back
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.8, y0=-2.4, y1=2.4, floor='planks', back='white', left='white', right='windows')), at=at(0, 0), yaw=YAW),
    ],
    views=[dict(eye=at(-.80, -.85, .95), target=at(.02, .14, .12), fov=46), dict(eye=at(.85, -.80, .95), target=at(0, .14, .12), fov=46)],
)


def success(r):
    q = r.angle('box/lid')
    return dict(open=q > 100, was_shut=r.angle('box/lid', 0) < 5, still=abs(q-r.angle('box/lid', -50)) < .5, hand_away=np.linalg.norm(r.points('box/lid')-r.frame('hand')[1], axis=1).min() > .06, lid_deg=q)
