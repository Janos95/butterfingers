"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0141/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14087.600,14095.040 | 14087.600–14095.040 s | Licence: CC BY 4.0

Put the cosmetics in the large drawer under the dresser. Recording: hifi3_put_the_cosmetics_in_the_large_drawer_under_the_dresser.

The left hand comes in holding a pink make-up brush, dips into the open wooden drawer and drops it at 4.5 s. The drawer's floor, right wall and
depth were clicked in the wrist video. Its left wall is always hidden behind the gripper: 300 mm between the walls is a guess from the head video.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat, quat_mat

hand = np.load(Path(__file__).with_suffix('.npz'))['initial_hand'].astype(float)
R = quat_mat(hand[3:7])
W, D, YAW, ORIGIN = .300, .327, 6.4, (-.0188, -.0486)       # between the walls, front to back; the inner right front corner

scene = dict(
    title='Put the makeup brush in the large drawer under the dresser', task='hifi3_put_the_cosmetics_in_the_large_drawer_under_the_dresser', exposure=1.0, holding=.0103,
    objects=[
        dict(name='brush', model='makeup_brush', at=hand[:3].tolist(), quat=mat_quat(R).tolist(), mass=.012, friction=.6),
        dict(name='desk', model=('kidney_desk', dict(width=W, depth=D, out=.200, floor=-.60)), at=[*ORIGIN, 0], yaw=YAW, joints={'drawer': dict(mass=1.6, damping=8, friction=4, mu=.5, q0=.200)}),
        dict(name='room', model=('storage_hall', dict(x0=-2.2, x1=3.4, y0=-3.0, y1=.80, floor='epoxy', right='windows')), at=[0, 0, .14], yaw=YAW),
    ],
    views=[dict(eye=(-.38, -.62, .62), target=(-.08, .12, .05), fov=46), dict(eye=(-.42, -.22, .42), target=(-.14, .06, .03), fov=46)],
)


def success(r):
    # The drawer's body frame is that of the desk: the whole brush lies on the drawer's floor, between its walls.
    p, q = r.points('brush', 'desk/drawer'), r.angle('desk/drawer')
    return dict(set_down=r.falls('brush') < 1.3,
                in_drawer=p[:, 0].min() > -W and p[:, 0].max() < 0 and p[:, 1].min() > .200 and p[:, 1].max() < .200+D and p[:, 2].min() > -.003 and p[:, 2].max() < .040,
                drawer_open=q > .17, still=r.speed('brush') < .02, released=np.linalg.norm(r.points('brush')-r.frame('hand')[1], axis=1).min() > .06)
