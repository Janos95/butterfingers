"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0270/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=4412.000,4420.120 | 4412.000–4420.120 s | Licence: CC BY 4.0

Put the noodles into the microwave. Recording: hifi3_put_the_noodles_into_the_microwave.

The hand holds the plate by its rim from the start. The jaws open from 5.5 to 6 s with the plate on the turntable, while the hand rolls.
Oven, plate, stool and wall were measured in the wrist video, its camera fitted to the recorded hand path.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

hand = np.load(SIMS/'noodles_in_microwave/noodles_in_microwave.npz')['initial_hand']
H = quat_mat(hand[3:7])
n = H@np.array([1, .045, .23])/np.linalg.norm([1, .045, .23])      # the plate's normal: it hangs down towards the hand by as much as its rim rises
rim = hand[:3]+H@np.array([.0167, .0010, -.0555])        # middle of the rim's circle
back = H[:, 2]-(H[:, 2]@n)*n                             # the plate's own y points at the hand
back /= np.linalg.norm(back)
turn = np.column_stack([np.cross(back, n), back, n])
plate, quat = rim-.0150*n, mat_quat(turn).tolist()

scene = dict(
    title='Put the plate with the noodles into the microwave', task='hifi3_put_the_noodles_into_the_microwave', exposure=.6, holding=.0056,
    objects=[
        dict(name='plate', model='shallow_plate', at=plate.tolist(), quat=quat, mass=.11, friction=.5),
        dict(name='noodles', model='noodles', at=(plate+.004*back+.0044*n).tolist(), quat=quat, mass=.030, friction=.8),
        dict(name='microwave', model=('compact_microwave', dict(angle=-95.)), at=[.180, .357, 0], yaw=-55.7),
        dict(name='stool', model=('white_stool', dict(height=.433)), at=[.180, .357, 0], yaw=-55.7),
        dict(name='mop', model='mop', at=[-.366, 1.040, -.433], yaw=-55.7),
        dict(name='railing', model='railing', at=[-.076, 2.851, -.433], yaw=34.3),
        dict(name='room', model=('white_room', dict(x0=-4.2, hall=-1.45, floor=.433, h=1.9, ledge=None)), at=[0.465, 0.5514, 0], yaw=-55.7),
    ],
    views=[dict(eye=(-.10, -.52, .56), target=(.20, .36, .08), fov=60), dict(eye=(-.22, -.02, .36), target=(.24, .40, .07), fov=54)],
)


def success(r):
    p, b = r.points('plate', 'microwave'), r.points('noodles', 'plate')
    return dict(inside=np.abs(p[:, 0]).max() < .141 and p[:, 1].min() > 0 and p[:, 1].max() < .300, on_turntable=.036 < p[:, 2].min() < .047, upright=r.tilt('plate') < 4,
                noodles_on_plate=np.hypot(b[:, 0], b[:, 1]).max() < .068 and b[:, 2].min() > .002, still=r.speed('plate') < .02 and r.speed('noodles') < .02,
                released=r.distance('hand', 'plate') > .15)
