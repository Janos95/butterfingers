"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0203/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=790.840,802.200 | 790.840–802.200 s | Licence: CC BY 4.0

Put the stir stick into the cup. Recording: hifi2_put_the_stir_stick_into_the_cup.

The hand holds the stick by its middle from the start. Both its ends, seen by the head camera at six moments and by the wrist camera, lie on
one line of the hand; the stick is 23 cm long. The lower end goes over the rim at 5.7 s and meets the bottom at about 6.3 s; the jaws open at
6.65 s. The rim of the cup seen by both cameras, and dark marks of the table, give the cup and the height of the table.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

STAR, BALL = np.array([0, .0997, .0304]), np.array([0, -.1102, -.0367])     # middle of the star and lower end, in the frame of the hand
hand = np.load(SIMS/'stir_stick_in/stir_stick_in.npz')['initial_hand']
R = quat_mat(hand[3:7])
up = (STAR-BALL)/np.linalg.norm(STAR-BALL)
tip = STAR+.0215*up                                      # upper point of the star
length = float(np.linalg.norm(tip-BALL))

scene = dict(
    title='Put the stir stick into the cup', task='hifi2_put_the_stir_stick_into_the_cup', exposure=1.6, holding=.0044,
    objects=[
        dict(name='stick', model=('star_stick', dict(length=round(length, 4), rod=.0022, tube=.0019)), at=(hand[:3]+R @ tip).tolist(),
             quat=mat_quat(np.column_stack([R[:, 0], R @ np.cross(up, [1, 0, 0]), R @ up])).tolist(), mass=.012, friction=.5),
        dict(name='cup', model=('plain_cup', dict(r=.0385, height=.084, rgb=(.60, .59, .50))), at=[.017, .366, 0], yaw=100, mass=.24, friction=.5),
        dict(name='table', model='veined_table', at=[.05, .39, 0], yaw=17),
        dict(name='box', model=('block', dict(size=(.060, .105, .050), r=.004, rgb=(.80, .70, .66))), at=[-.225, .365, 0], yaw=20),
        dict(name='strip', model='power_strip', at=[-1.55, .72, -.74], yaw=70),
        dict(name='carton', model=('carton', dict(size=(.42, .50, .42))), at=[1.65, .52, -.74], yaw=8),
        dict(name='bench', model='white_bench', at=[-.85, 1.75, 0], yaw=-25),
        dict(name='bench_far', model='white_bench', at=[-.9, 3.6, 0], yaw=8),
        dict(name='chair', model='shell_chair', at=[-1.65, 1.35, -.74], yaw=130),
        dict(name='room', model='glazed_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.44, -.18, .40), target=(.04, .36, .06), fov=56), dict(eye=(-.40, .06, .28), target=(.04, .38, .06), fov=54)],
)


def success(r):
    p = r.points('stick', 'cup')
    inside = p[(p[:, 2] < .080) & (np.hypot(p[:, 0], p[:, 1]) < .037)]
    return dict(cup_stays=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .10,
                in_cup=len(inside) > 0 and inside[:, 2].min() < .040 and r.points('stick')[:, 2].min() > .002, cup_upright=r.tilt('cup') < 30,
                still=r.speed('stick') < .03, released=np.linalg.norm(r.points('stick')-r.frame('hand')[1], axis=1).min() > .05)
