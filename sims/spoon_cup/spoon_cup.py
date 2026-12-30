"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0157/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=3253.240,3262.400 | 3253.240–3262.400 s | Licence: CC BY 4.0

Put the coffee spoon into the cup. Recording: hifi3_put_the_coffee_spoon_into_the_cup.

The hand already holds the spoon by the end of its handle when the recording starts. The wrist video shows where the
handle enters and leaves the jaws and where the bowl begins: it hangs LEAN degrees forward of the direction straight
down across the fingers and crosses the middle of the pads BACK metres behind their centre. Where the hand is lowest (6.1 s) the bowl of the
spoon touches the bottom of the cup and its handle crosses the rim; that places the cup and the table.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

LEAN, HELD, BACK = 21., .0265, .0058                     # degrees; metres from the end of the handle; metres
hand = np.load(SIMS/'spoon_cup/spoon_cup.npz')['initial_hand']
R, a = quat_mat(hand[3:7]), np.radians(LEAN)
down = R @ [0, -np.cos(a), -np.sin(a)]

scene = dict(
    title='Put the coffee spoon into the cup', task='hifi3_put_the_coffee_spoon_into_the_cup', exposure=1.7, holding=.0031,
    objects=[
        dict(name='spoon', model='spoon', at=(hand[:3]+BACK*R[:, 2]-HELD*down).tolist(), quat=mat_quat(np.column_stack([-R[:, 0], np.cross(down, R[:, 0]), -down])).tolist(),
             mass=.022, friction=.5),
        dict(name='cup', model='cup', at=[-.1250, .3290, 0], yaw=32, mass=.24, friction=.5),
        dict(name='table', model=('table', dict(x0=-1.02, x1=.08, y0=.17, y1=.80, white=True)), at=[0, 0, 0]),
        dict(name='vase', model='vase', at=[-.88, .66, 0], mass=.45),
        dict(name='chair', model='chair', at=[.50, .62, -.74], yaw=-75),
        dict(name='strip', model='power_strip', at=[.46, .55, -.2348], yaw=20),
        dict(name='desk', model='table', at=[1.452, .390, 0], yaw=94),
        dict(name='room', model=('room', dict(floor='planks', rack=False)), at=[.3, -1.45, 0], yaw=-90),
    ],
    views=[dict(eye=(.42, -.30, .46), target=(-.12, .30, .06), fov=58), dict(eye=(-.50, -.02, .30), target=(-.10, .33, .05), fov=52)],
)


def success(r):
    p = r.points('spoon', 'cup')
    inside = p[(p[:, 2] < .060) & (np.hypot(p[:, 0], p[:, 1]) < .047)]
    return dict(set_down=r.falls('spoon') < 1.3,
                cup_stays=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .10,
                others_stay=np.linalg.norm(r.track('vase')[-1]-r.track('vase')[0]) < .06 and abs(r.tilt('vase')-r.tilt('vase', 0)) < 30,
                in_cup=len(inside) > 0 and inside[:, 2].min() < .02 and r.points('spoon')[:, 2].min() > .003, cup_upright=r.tilt('cup') < 30,
                still=r.speed('spoon') < .02, released=np.linalg.norm(r.points('spoon')-r.frame('hand')[1], axis=1).min() > .05)
