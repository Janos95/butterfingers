"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0116/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8351.920,8365.440 | 8351.920–8365.440 s | Licence: CC BY 4.0

Pick up the drawer items and put them back. Recording: hifi3_pick_up_and_put_back_drawer_items.

A blue shampoo bottle stands on the shelf of a bathroom vanity with open doors. The jaws reach under the counter, take the bottle at 6 s, bring
it out and set it on the marble counter to the left of the basin at 10.8 s. Shelf, counter, basin and bottle were fitted to the wrist video:
the counter is 536 mm above the shelf, and the bottle is held 100 mm above its foot in both places.
"""
import numpy as np

from engine.success import settled

SHELF = -.536

scene = dict(
    title='Take the blue shampoo bottle out of the cabinet and stand it on the counter, to the left of the basin as you face the cabinet', task='hifi3_pick_up_and_put_back_drawer_items', exposure=1.05,
    objects=[
        dict(name='bottle', model='shampoo', at=[.0930, .3600, SHELF+.0002], yaw=12, mass=.22, friction=.6),
        dict(name='vanity', model='marble_vanity', at=[-0.2346, 0.3531, 0], yaw=-15.3),
        dict(name='lotion', model=('shampoo', dict(rgb=(.80, .55, .52), height=.180, half=(.020, .031), label=(.62, .16, .20))), at=[0.3837, 0.3394, SHELF+.0002], yaw=60),
        dict(name='chair', model='wire_chair', at=[-.62, 1.05, -.74], yaw=70),
        dict(name='sofa', model='striped_sofa', at=[-1.032, 3.137, -.74], yaw=-8),
        dict(name='room', model=('storage_hall', dict(floor='marble', x0=-2.6, x1=2.6, y0=-2.2, y1=3.9)), at=[0, 0, 0], yaw=-8),
    ],
    views=[dict(eye=(-.62, -.62, .55), target=(.05, .45, -.20), fov=56), dict(eye=(.10, -.75, -.12), target=(.06, .45, -.30), fov=56)],
)


def success(r):
    z, p = r.frame('bottle')[1][2], r.points('bottle', 'vanity')
    return dict(on_counter=abs(z) < .003 and p[:, 0].min() > 0 and p[:, 0].max() < .205 and p[:, 1].min() > 0 and p[:, 1].max() < .51, upright=settled(r, 'bottle'),
                put_down=r.falls('bottle') < 1., still=r.speed('bottle') < .02, released=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() > .03)
