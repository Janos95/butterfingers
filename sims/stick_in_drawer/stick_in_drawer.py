"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0009/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9458.840,9469.720 | 9458.840–9469.720 s | Licence: CC BY 4.0

Put the makeup tools into the small drawer on the dresser. Recording: hifi3_put_the_makeup_tools_into_the_small_drawer_on_the_dresser.

The hand comes in holding a black stick of foundation and lets it fall into the open right-hand drawer at 6.4 s. The drawer's front and knob were
clicked in the wrist video. The dresser then stands 30 mm further back than clicked, with its drawer pulled out 122 mm: the gripper goes down between
the drawer's front and the edge of the tier above, and only there is room for it.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat, quat_mat

hand = np.load(Path(__file__).with_suffix('.npz'))['initial_hand'].astype(float)
R = quat_mat(hand[3:7])
YAW, FACE, H = -97.4, (0.2378, 0.1581), .760                 # the drawer's closed face, height of the dresser

scene = dict(
    title='Put the makeup tools into the small drawer', task='hifi3_put_the_makeup_tools_into_the_small_drawer_on_the_dresser', exposure=1.1, holding=.0236,
    objects=[
        dict(name='stick', model='foundation', at=(hand[:3]+R @ [0, -.004, .001]).tolist(), quat=mat_quat(R).tolist(), mass=.045, friction=.55),
        dict(name='dresser', model=('rococo_dresser', dict(over=.030)), at=[*FACE, -H], yaw=YAW, joints={'drawer': dict(mass=.35, damping=3, friction=1.5, mu=.5, q0=.122, limits=[0., .125]), 'left_drawer': dict(mass=.35, damping=3, friction=1.5, mu=.6)}),
        dict(name='room', model=('storage_hall', dict(x0=-3.0, x1=2.2, y0=-2.6, y1=.46, floor='epoxy', left='windows')), at=[.17, .16, -.02], yaw=YAW),
    ],
    views=[dict(eye=(-.42, -.16, .46), target=(.12, .20, .05), fov=54), dict(eye=(.02, -.24, .50), target=(.13, .16, .05), fov=50)],
)


def success(r):
    # The drawer's body frame is that of the dresser: the whole stick lies in the tray, below its rim.
    p, q = r.points('stick', 'dresser/drawer'), r.angle('dresser/drawer')
    return dict(set_down=r.falls('stick') < 1.3,
                in_drawer=np.abs(p[:, 0]).max() < .078 and p[:, 1].min() > .008 and p[:, 1].max() < .156 and p[:, 2].min() > H+.012 and p[:, 2].max() < H+.072, drawer_open=q > .08,
                still=r.speed('stick') < .02, released=np.linalg.norm(r.points('stick')-r.frame('hand')[1], axis=1).min() > .06)
