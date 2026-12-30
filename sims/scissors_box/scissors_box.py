"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0172/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17349.360,17361.000 | 17349.360–17361.000 s | Licence: CC BY 4.0

Put the scissors in the storage box. Recording: hifi2_put_the_scissors_in_the_storage_box.

The hand starts with the scissors: its fingertips stand in the two finger loops and squeeze the inner bars together. It lays them
into the open half of the box and lets go at 8.1 s. The wrist camera was fitted to the hand path with tracked background points; the
corners of the box, clicked in four frames, then fit one box model within 2 pixels, which gives its size, place and height.
The jaws never close empty here, so their closed angle was read off the jaw opening in the wrist video.
It stands 9 mm further right than those corners say; there the loops clear its side wall, as in the video.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

hand = np.load(SIMS/'scissors_box/scissors_box.npz')['initial_hand']
R = quat_mat(hand[3:7])
a = np.radians(-10.75)                                    # blades hanging below the pinch through the loops
rest = R @ [[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]

scene = dict(
    title='Put the scissors in the storage box', task='hifi2_put_the_scissors_in_the_storage_box', exposure=1.3, holding=.0202,
    objects=[
        dict(name='scissors', model='scissors', at=(hand[:3]+R @ [0, 0, -.003]).tolist(), quat=mat_quat(rest).tolist(), mass=.032, friction=.5),
        dict(name='box', model='storage_box', at=[.2095, .4825, 0], yaw=70.5, mass=.62, friction=.5),
        dict(name='table', model=('oiled_table', dict(r=.53)), at=[-.24, .35, 0]),
        dict(name='vase', model='rose_vase', at=[-.20, .66, 0], mass=.5),
        dict(name='chair', model='chair', at=[1.262, 1.292, -.74], yaw=-40),
        dict(name='desk', model=('table', dict(x0=-.6, x1=.6, y0=-.35, y1=.35, white=True)), at=[.55, 1.90, 0]),
        dict(name='room', model=('storage_hall', dict(left='glass', x0=-.85, x1=3.6)), at=[0, 0, 0], yaw=0),
    ],
    views=[dict(eye=(.62, -.10, .48), target=(.06, .50, .03), fov=54), dict(eye=(.55, .62, .34), target=(.10, .52, .02), fov=54)],
)


def success(r):
    p = r.points('scissors', 'box')
    return dict(box_stays=np.linalg.norm(r.track('box')[-1]-r.track('box')[0]) < .10,
                others_stay=np.linalg.norm(r.track('vase')[-1]-r.track('vase')[0]) < .06 and abs(r.tilt('vase')-r.tilt('vase', 0)) < 30,
                set_down=r.falls('scissors') < 1.3,
                in_box=np.abs(p[:, 0]).max() < .124 and p[:, 1].min() > 0 and p[:, 1].max() < .135 and -.003 < p[:, 2].min() < .012 and p[:, 2].max() < .066,
                box_in_place=r.tilt('box') < 2, box_moved_mm=1e3*np.linalg.norm(r.track('box')[-1]-r.track('box')[0]),
                still=r.speed('scissors') < .02 and r.speed('box') < .02, released=np.linalg.norm(r.points('scissors')-r.frame('hand')[1], axis=1).min() > .10)
