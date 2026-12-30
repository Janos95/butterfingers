"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0135/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18532.000,18542.200 | 18532.000–18542.200 s | Licence: CC BY 4.0

Set the tea bucket down beside the water dispenser. Recording: hifi3_put_down_the_tea_bucket, TABLE_Z 1.460: z = 0 is the floor.

The hand holds the bucket from the start by the flat strap of its handle. In the video the closed fingertips are hooked under the strap, which lies
in the hollow behind the pads; these jaws have no such hollow, so they hold the strap by its two edges, 43 mm behind the tip, 19 mm open.
Start the Franka at the strap width with the same 16.5 mm jaw target as during the carry. Play holds the first target while the
player thinks, so a ramp into the grip lets the strap slip out. The bucket leans during the carry and stands upright at release."""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

TOP, SPOT = .3434, .043                                   # middle of the strap above the floor, behind the tip of the hand
goals = np.load(SIMS/'bucket_down/bucket_down.npz')['source_goals'][:, 0]
down = goals[570]                                         # 5.7 s: the bucket reaches the floor, the jaws are still closed
D = quat_mat(down[3:7])
c, s = -D[:2, 1]/np.linalg.norm(D[:2, 1])
stand = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])     # the strap runs along the hand's y, from the thumb side to the far end
AT = down[:3]+D @ [0, 0, SPOT]
AT = np.array([AT[0], AT[1], .0005])
if True:                                                  # the handle leans: the foot of the bucket is not under the strap
    AT[:2] += stand[:2, 1]*(TOP-.203)*np.tan(np.radians(11))
hand = goals[0]
R = quat_mat(hand[3:7])

scene = dict(
    title='Put down the tea bucket', task='hifi3_put_down_the_tea_bucket', exposure=1.2, holding=.019,
    objects=[
        dict(name='bucket', model='tea_bucket', at=(hand[:3]+R @ D.T @ (AT-down[:3])).tolist(), quat=mat_quat(R @ D.T @ stand).tolist(), mass=.75, friction=.5),
        dict(name='dispenser', model='water_dispenser', at=[-.275, -.035, 0], yaw=2),
        dict(name='jug_1', model='water_jug', at=[.235, .150, 0], yaw=20),
        dict(name='jug_2', model='water_jug', at=[.475, .165, 0], yaw=-15),
        dict(name='jug_3', model='water_jug', at=[.715, .160, 0], yaw=8),
        dict(name='railing', model=('railing', dict(length=1.6)), at=[1.05, -.75, 0], yaw=75),
        dict(name='bench', model=('white_desk', dict(size=(1.1, .55))), at=[-.98, -.85, .74], yaw=60),
        dict(name='room', model=('loft', dict(x0=-1.6, x1=4.2, y0=-3.6, y1=.32, floor='planks', back='white', left='white')), at=[0, 0, 0], yaw=2),
    ],
    views=[dict(eye=(1.05, -1.0, 1.25), target=(-.03, .03, .42), fov=56), dict(eye=(-.55, -1.35, 1.25), target=(.02, .03, .42), fov=56)],
)


def success(r):
    p = r.frame('bucket')[1]
    return dict(on_floor=-.003 < p[2] < .004, upright=r.tilt('bucket') < 2, still=r.speed('bucket') < .02,
                hand_clear=np.linalg.norm(r.points('bucket')-r.frame('hand')[1], axis=1).min() > .05, put_softly=r.falls('bucket') < 1.3)
