"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0029/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13842.520,13854.720 | 13842.520–13854.720 s | Licence: CC BY 4.0

Put the hair dryer in the large drawer beneath the dresser. Recording: hifi2_put_the_hair_dryer_in_the_large_drawer_beneath_the_dresser.

The hand starts with a hair dryer, its cord wound round the handle, lowers it into the wide white drawer and lets go, turning the fingers straight down. The jaws give way slowly from
5.4 s (45 to 50 mm at 7.6 s), because the cord does; the rigid cord comes free at about 7 s, 8 mm above the floor. Drawer and desk were fitted to clicked points of the wrist
video (4 px off), the dryer's size and place in the hand to its outline, to about 5 mm.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat, quat_mat

hand = np.load(Path(__file__).with_suffix('.npz'))['initial_hand'].astype(float)
R, LEAN = quat_mat(hand[3:7]), np.radians(14.)
A = np.array([[1, 0, 0], [0, np.cos(LEAN), -np.sin(LEAN)], [0, np.sin(LEAN), np.cos(LEAN)]])
YAW, CORNER, OUT, W, D = 11.4-90, (-.105, .468), .2700, .572, .314         # the drawer's inner left front corner


def at(x, y, z=0.):
    """A place given in the desk's own frame, its height above the drawer's floor."""
    a = np.radians(YAW)
    return [float(CORNER[0]+x*np.cos(a)-y*np.sin(a)), float(CORNER[1]+x*np.sin(a)+y*np.cos(a)), z]


scene = dict(
    title='Lay the hair dryer in the large drawer beneath the dresser so that nothing of it sticks up above the rim', task='hifi2_put_the_hair_dryer_in_the_large_drawer_beneath_the_dresser', exposure=1.0, holding=.0470,
    objects=[
        dict(name='dryer', model='cream_dryer', at=(hand[:3]+R@A@[-.011, .093, 0]).tolist(), quat=mat_quat(R@A).tolist(), mass=.36, friction=.6),
        dict(name='desk', model=('white_hutch_desk', dict(width=W, depth=D, edge=OUT)), at=at(0, 0), yaw=YAW, joints={'drawer': dict(mass=4., damping=14, friction=6, mu=.5, q0=OUT+.0135)}),
        dict(name='plant', model='flower_pot', at=at(-.28, .36, .1433)),
        dict(name='robot', model='delivery_robot', at=at(-1.55, -.05, -.600), yaw=YAW+8),
        dict(name='robot_2', model='delivery_robot', at=at(-1.62, .53, -.600), yaw=YAW-6),
        dict(name='room', model=('storage_hall', dict(x0=-4.0, x1=2.2, y0=-3.2, y1=.0, floor='epoxy', front='windows')), at=at(0, OUT+.555, .140), yaw=YAW),
    ],
    views=[dict(eye=(-.62, -.35, .72), target=(.06, .15, .02), fov=54), dict(eye=(-.30, -.10, .55), target=(.06, .17, .0), fov=48)],
)


def success(r):
    # The drawer's body frame is that of the desk: the whole dryer lies in it, below its rim.
    p, q = r.points('dryer', 'desk/drawer'), r.angle('desk/drawer')
    y = p[:, 1]-(OUT+.0135)
    return dict(set_down=r.falls('dryer') < 1.3,
                in_drawer=p[:, 0].min() > 0 and p[:, 0].max() < W and y.min() > 0 and y.max() < D and -.004 < p[:, 2].min() < .006 and p[:, 2].max() < .098,
                drawer_open=q > OUT-.02, still=r.speed('dryer') < .02, released=np.linalg.norm(r.points('dryer')-r.frame('hand')[1], axis=1).min() > .06)
