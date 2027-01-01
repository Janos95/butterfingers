"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw/blob/main/data/egocentric_household_tasks_imu/shard-00698.tar | 395–423.7 s | Licence: Apache-2.0

Reka AI, RekaDaily 9fb91cea-3bfa-44e8-8a2c-1d18bead0c34. Finger-tightening
the second screw after turning the rack over. Start with both strips on the
screw and the thread caught. The table supports the rack instead of a lap
and a steadying hand. The first fastener forms the common pivot.
Estimated from fingers: 15 mm flat steel, 300 mm arms, 180 x 20 mm beech grip.
M6 x 12, socket, head height, four turns left, friction and masses estimated.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from engine.compile import mat_quat
from engine.materials import loose
from tools.run import path

# Resting on the first screw head and the two far corners.
R = Rotation.from_rotvec([-.012, -.0266, 0.]).as_matrix()
BASE = np.array([.12, 0., .01026])
SEAT = .183
UP = .004
DOWN = np.diag([1., -1., -1.])

scene = dict(
    title='Finish screwing the black socket head screw into the upper end of the wooden basket handle by hand. Turn it clockwise until its flange sits flat against the black frame, then let go and leave the rack resting on its side.',
    task='basket_handle_screw', exposure=1., metric_contacts=True, start_over='path first',
    objects=[
        dict(name='rack', model='basket_stand', at=BASE.tolist(), quat=mat_quat(R).tolist(),
             **loose('wood', .058), thread_mu=.15,
             joints={k: dict(mass=.134, friction=.015, damping=.001, mu=.4) for k in ('outer', 'inner')}),
        dict(name='screw', model='rack_screw', at=(BASE+R[:, 2]*(SEAT+UP)).tolist(),
             quat=mat_quat(R@DOWN).tolist(), thread_mu=.15, **loose('metal', .009)),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.30, -.55, .52), target=(-.025, 0, .11), fov=38),
           dict(eye=(.21, -.14, .33), target=(.104, 0, .19), fov=32)],
)


def success(r):
    A, a = r.frame('rack')
    B, b = r.frame('screw')
    p = A.T @ (b-a)
    gap = p[2]-SEAT
    return dict(seated=abs(gap) < .0002, centered=np.linalg.norm(p[:2]) < .0005,
                aligned=A[:, 2] @ B[:, 2] < -np.cos(np.radians(2)),
                on_side=A[2, 2] > .98 and a[2] < .015, released=r.released('screw', 'rack'),
                still=r.speed('screw') < .01, gap_mm=float(gap*1000))


def demo():
    keys = []

    def key(t, turn, gap, lift=0.):
        angle = 82.-164.*turn
        rot = R @ Rotation.from_euler('z', angle, degrees=True).as_matrix()
        travel = min(UP, (i+turn)*.001*164/360)
        p = BASE + R[:, 2]*(SEAT+UP-travel+.0106+lift)
        keys.append((t, p, rot, gap))

    i = 0
    key(0, 0, .038, .075)
    for i in range(9):
        t = .7+3.1*i
        key(t, 0, .022)
        key(t+.25, 0, .010)
        for j in range(5):
            key(t+.40+.32*j, j/4, .010)
        key(t+1.83, 1, .010)
        key(t+2.04, 1, .022)
        if i < 8:
            for j in range(1, 4):
                key(t+2.04+.265*j, 1-j/4, .022)
    key(t+2.65, 1, .04, .075)
    key(t+3.0, 1, .04, .075)
    return path(keys)
