"""Source: https://www.youtube.com/watch?v=wrYWCb4CizA | 305.5–312 s | Licence: CC BY

El Doc Logan, https://www.youtube.com/watch?v=wrYWCb4CizA
305.5–312 s, CC BY. The ladder arrives already held. Estimated from fingers
and ~25 px across vs ~10 px rung pitch. Rail thickness, wood density, sockets
and hidden arrangement inferred. Short ends of the held ladder point down. All three supports and the stand are loose.
"""
import numpy as np
from engine.materials import loose


def ladder(name, at, quat=(0, 0, 0, 1)):
    return dict(name=name, model='wooden_ladder', at=at, quat=list(quat), **loose('wood', .0025))


scene = dict(
    task='ladder_on_cloud', exposure=.65, holding=.0258, clearance=.32,
    title='Add the small ladder to the ladders standing on the cloud, so that it rests only on the other ladders and nothing falls. Move the hand away.',
    objects=[ladder('new', [.037, 0, .171], [.70710678, .70710678, 0, 0]),
             ladder('front', [0, -.0065, .05303]), ladder('back', [0, .008, .05301]),
             ladder('leaning', [.00202, -.03465, .05794], [-.28062, 0, 0, .95982]),
             dict(name='base', model='cloud_block', at=[0, 0, .00005], **loose('plastic', .145)),
             dict(name='bench', model='ladder_table', at=[0, 0, 0]),
             dict(name='room', model=('loft', dict(x0=-2., x1=2., y0=-2., y1=1.)), at=[0, 0, -.75])],
    views=[dict(eye=(.063, -.316, .209), target=(0, 0, .110), fov=51),
           dict(eye=(.252, .181, .232), target=(0, 0, .110), fov=51)])


def success(r):
    return dict(above=r.points('new', 'base')[:, 2].min() > .0153,
                standing=all(r.tilt(n) < 45 and r.frame(n)[1][2] > .043 for n in ('front', 'back', 'leaning')),
                stable=all(r.speed(n) < .012 for n in ('front', 'back', 'leaning', 'new', 'base')),
                released=np.linalg.norm(r.points('new', 'hand'), axis=1).min() > .055)
