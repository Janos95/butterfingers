"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0125/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=6756.720,6771.800 | 6756.720–6771.800 s | Licence: CC BY 4.0

Put the blue block into the red and white basket. Recording: hifi4_tidy_up_the_building_blocks__0125_580, left hand, from 7.6 s on.

The recording puts two blocks away, first the wooden one, then the blue one. Here the wooden block still lies where it was, 14 cm beside
the path. The jaws close on the blue cube at 10.2 s of the recording, lift it over the rim and drop it into the basket at 12.3 s, 2 cm above the rim.
Blue block, cup and basket from four wrist frames each, to 4 to 10 mm; the table's height from the squares of its cloth. The basket's blocks are fixed. A guess: how high they lie, the room.
"""
from pathlib import Path

import numpy as np

from engine.materials import loose

RIM = .188
scene = dict(
    title='Put the blue block into the red and white basket', task='hifi4_tidy_up_the_building_blocks__0125_580', exposure=1., begins=7.6, work=np.load(Path(__file__).with_name('blue_block_to_basket.npz'))['work'].tolist(),          # the ways to both blocks
    objects=[
        dict(name='blue', model='vanity_cube', at=[-.0960, .3420, .0003], yaw=-33.2, **loose('wood', .022)),
        dict(name='wood', model='wooden_bridge', at=[-.2340, .2710, .0003], yaw=62, **loose('wood', .045)),
        dict(name='basket', model='vanity_basket', at=[.194, .218, .0003], yaw=30, **loose('plastic', .90)),
        dict(name='cup', model=('tumbler_cup', dict(r=.042, foot=.029, height=.105, rgb=(.55, .80, .78))), at=[.014, .390, .0003], **loose('plastic', .040)),
        dict(name='table', model=('grid_cloth_table', dict(width=.86, depth=1.10, drop=.10)), at=[-.05, .44, 0]),
        dict(name='chair', model='office_chair', at=[.80, .55, -.7398], yaw=-70),
        dict(name='chair2', model='office_chair', at=[-1.15, 1.0, -.7398], yaw=60),
        dict(name='desk', model=('block', dict(size=(1.2, .6, .74), rgb=(.70, .66, .42))), at=[.6, 2.2, -.7398]),
        dict(name='room', model=('storage_hall', dict(floor='planks', x0=-2.6, x1=2.6, y0=-2.6, y1=3.0)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.42, .66), target=(-.02, .26, .05), fov=50), dict(eye=(.62, -.35, .72), target=(-.02, .26, .05), fov=50)],
)


def success(r):
    p, b = r.points('blue'), r.track('basket')
    c, moved = (p.max(0)+p.min(0))/2, lambda n: np.linalg.norm(r.track(n)[-1]-r.track(n)[0])
    return dict(in_basket=np.linalg.norm(c[:2]-b[-1][:2]) < .085 and .03 < c[2] < RIM-.010, basket_stands=r.tilt('basket') < 30 and moved('basket') < .06, other_stays=moved('wood') < .06, cup_stays=moved('cup') < .06 and r.tilt('cup') < 30,
                still=r.speed('blue') < .03, put_down=r.falls('blue') < 1.7, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04, low_m=float(p[:, 2].min()))
