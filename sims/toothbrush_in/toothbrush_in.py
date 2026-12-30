"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0134/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=14855.760,14865.040 | 14855.760–14865.040 s | Licence: CC BY 4.0

Put the toothbrush into the cup. Recording: hifi_put_the_toothbrush_into_the_cup.

The hand holds the brush from the start, just below its thumb rest, bristles towards the left jaw. Both ends of the brush lie on one line of
the hand in the head and wrist videos. The jaws open at 7.3 s with the butt well below the rim, and the brush drops the last centimetres. The rim of
the dark tumbler was fitted in four head frames; its height comes from the length of brush that disappears in it.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

HEAD, BUTT = np.array([0, .1080, .0215]), np.array([0, -.0710, -.0159])      # both ends in the frame of the hand
hand = np.load(SIMS/'toothbrush_in/toothbrush_in.npz')['initial_hand']
R = quat_mat(hand[3:7])
up = (HEAD-BUTT)/np.linalg.norm(HEAD-BUTT)

scene = dict(
    title='Put the toothbrush into the cup', task='hifi_put_the_toothbrush_into_the_cup', exposure=1.4, holding=.0088,
    objects=[
        dict(name='brush', model='toothbrush', at=(hand[:3]+R @ HEAD).tolist(), quat=mat_quat(np.column_stack([R[:, 0], R @ np.cross(up, [1, 0, 0]), R @ up])).tolist(), mass=.015, friction=.5),
        dict(name='cup', model='tumbler_cup', at=[.055, .435, 0], mass=.075, friction=.5),
        dict(name='vanity', model='vanity', at=[-.05, .183, -.865], yaw=3, joints={'drawer': dict(mass=2.4, damping=5, friction=2.)}),
        dict(name='basin', model='oval_basin', at=[.615, .345, -.865], yaw=20),
        dict(name='carton_a', model=('carton', dict(size=(.42, .36, .40))), at=[1.18, .36, -.865], yaw=-12),
        dict(name='carton_b', model=('carton', dict(size=(.36, .44, .34))), at=[1.12, -.22, -.865], yaw=8),
        dict(name='room', model='bathroom', at=[-.05, .183, -.865], yaw=3),
    ],
    views=[dict(eye=(.55, -.20, .55), target=(.03, .42, .06), fov=56), dict(eye=(-.36, -.05, .36), target=(.05, .42, .06), fov=54)],
)


def success(r):
    p = r.points('brush', 'cup')
    inside = p[(p[:, 2] < .105) & (np.hypot(p[:, 0], p[:, 1]) < .035)]
    return dict(cup_stays=np.linalg.norm(r.track('cup')[-1]-r.track('cup')[0]) < .10,
                in_cup=len(inside) > 0 and inside[:, 2].min() < .015 and r.points('brush')[:, 2].min() > .002, cup_upright=r.tilt('cup') < 30,
                still=r.speed('brush') < .03, released=np.linalg.norm(r.points('brush')-r.frame('hand')[1], axis=1).min() > .05)
