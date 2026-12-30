"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0154/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=19123.560,19132.640 | 19123.560–19132.640 s | Licence: CC BY 4.0

Put the food tray into the microwave. Recording: hifi2_put_the_disposable_food_container_in_the_microwave.

The hand holds the paper tray at one corner from the start, one jaw on its rim and one under its floor. The jaws open from 6.5 s on
with the tray on the turntable. Tray, oven, table and vase were measured in the wrist video, its camera fitted to the recorded hand path.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

hand = np.load(SIMS/'tray_in_microwave/tray_in_microwave.npz')['initial_hand']
H, h = quat_mat(hand[3:7]), .052                         # the tray is as high as the jaws are open
long = H@np.array([0, .571, -.821])                      # its long side, 55 degrees off the fingers
up = -H[:, 0]
tray = hand[:3]+H@np.array([h/2, .005, -.074])

scene = dict(
    title='Put the food tray into the microwave', task='hifi2_put_the_disposable_food_container_in_the_microwave', exposure=.6, holding=.0530,
    objects=[
        dict(name='tray', model=('kraft_tray', dict(size=(.172, .108, h))), at=tray.tolist(), quat=mat_quat(np.column_stack([long, np.cross(up, long), up])).tolist(), mass=.022, friction=.6),
        dict(name='microwave', model=('compact_microwave', dict(door='dark', angle=-95., cord=False)), at=[.169, .655, 0], yaw=-18.8),
        dict(name='lead', model='oven_lead', at=[0.2679, 0.7904, .2472], yaw=-18.8),
        dict(name='vase', model=('vase', dict(height=.150, blossoms=14, rgb=(.86, .89, .88), petals=(.93, .94, .88))), at=[0.6405, 0.7058, 0]),
        dict(name='table', model=('table', dict(x0=-.50, x1=.62, y0=-.44, y1=.345, white=True)), at=[.169, .655, 0], yaw=-18.8),
        dict(name='chair', model='chair', at=[1.2687, -0.4588, -.74], yaw=70),
        dict(name='room', model=('white_room', dict(ledge=None)), at=[0.2866, 1.0005, 0], yaw=-18.8),
    ],
    views=[dict(eye=(.74, -.24, .58), target=(.19, .66, .08), fov=60), dict(eye=(.14, .02, .40), target=(.20, .72, .08), fov=54)],
)


def success(r):
    p = r.points('tray', 'microwave')
    return dict(inside=np.abs(p[:, 0]).max() < .141 and p[:, 1].min() > 0 and p[:, 1].max() < .300, on_turntable=.036 < p[:, 2].min() < .047, upright=r.tilt('tray') < 4,
                still=r.speed('tray') < .02, released=r.distance('hand', 'tray') > .15)
