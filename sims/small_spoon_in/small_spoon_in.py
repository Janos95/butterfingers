"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0195/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=16395.920,16405.920 | 16395.920–16405.920 s | Licence: CC BY 4.0

Put the small spoon into the cup. Recording: hifi_put_the_small_spoon_into_the_cup.

The hand already holds the spoon by its glazed end. In seven head frames the spoon lies on one line of the hand: LEAN degrees forward
of straight down across the fingers. At 4.2 s, just before the jaws open, its bowl touches the bottom of the cup; the same spoon seen leaning in
the cup afterwards, 128 mm long, gives the size of the cup and the height of the table.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

LEAN, TOP = 31.4, np.array([0, .0075, -.0047])           # degrees, and the upper end of the spoon in the frame of the hand
hand = np.load(SIMS/'small_spoon_in/small_spoon_in.npz')['initial_hand']
R, a = quat_mat(hand[3:7]), np.radians(LEAN)
down = R @ [0, -np.cos(a), -np.sin(a)]

scene = dict(
    title='Put the small spoon into the cup', task='hifi_put_the_small_spoon_into_the_cup', exposure=1.6, holding=.0085,
    objects=[
        dict(name='spoon', model='clover_spoon', at=(hand[:3]+R @ TOP).tolist(), quat=mat_quat(np.column_stack([R[:, 0], np.cross(-down, R[:, 0]), -down])).tolist(), mass=.0086, friction=.5,
             dense=dict(spoon_steel=7.9, brown_glaze=2.4)),          # steel with a ceramic end: its weight lies 62 mm from the bowl's tip; of one material throughout it would be 85, and it tips out over the rim
        dict(name='cup', model='enamel_mug', at=[.1090, .3710, 0], yaw=-30, mass=.13, friction=.5),
        dict(name='table', model='cloth_table', at=[.075, .43, 0], yaw=4),
        dict(name='chair', model='shell_chair', at=[-.56, .57, -.74], yaw=75),
        dict(name='rack', model='angle_rack', at=[-1.08, 1.02, -.74], yaw=90),
        dict(name='shelf', model='cubby_shelf', at=[2.48, 1.20, -.74], yaw=-90),
        dict(name='line_a', model=('block', dict(size=(.030, .62, .0012), r=.0003, rgb=(.55, .07, .06))), at=[-.80, .02, -.7392], yaw=8),
        dict(name='line_b', model=('block', dict(size=(.030, .62, .0012), r=.0003, rgb=(.55, .07, .06))), at=[.69, .05, -.7392], yaw=6),
        dict(name='room', model='stair_hall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.46, -.22, .40), target=(.09, .36, .03), fov=52), dict(eye=(-.30, .08, .26), target=(.10, .38, .03), fov=48)],
)


def success(r):
    p = r.points('spoon', 'cup')
    inside = p[(p[:, 2] < .050) & (np.hypot(p[:, 0], p[:, 1]) < .038)]
    return dict(hand_clear=np.linalg.norm(r.points('spoon')-r.frame('hand')[1], axis=1).min() > .05, set_down=r.falls('spoon') < 1.3,
                cup_stays=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .10,
                in_cup=len(inside) > 0 and inside[:, 2].min() < .015 and r.points('spoon')[:, 2].min() > .002, cup_upright=r.tilt('cup') < 30,
                still=r.speed('spoon') < .02, released=r.distance('hand', 'spoon') > .1)
