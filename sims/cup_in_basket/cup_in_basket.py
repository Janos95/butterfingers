"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0288/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=10843.800,10853.280 | 10843.800–10853.280 s | Licence: CC BY 4.0

Put the cup into the storage basket. Test only: held-out recording. Recording: hifi3_put_the_cup_into_the_storage_box.

The hand holds the cup by its wall from the start, one jaw inside, sets it upright into the basket and lets go of it at 6.6 s. The cup's width, lean and
bottom come from its outline in the wrist video (1 to 3 px), the basket from views of its rim straightened to a plan. The real cup is 87 mm tall and the
hand reaches 61 mm down into it; the rigid fingers are 40 mm wide and too thick for that, so this cup is cut off at 60 mm, its rim 34 mm above the pads.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

HIGH, RIM = .060, .034       # the rim is RIM above the middle of the pads, along the cup
start = np.load(SIMS/'cup_in_basket/cup_in_basket.npz')['initial_hand']
up = np.array([0, -.36, .933])/np.hypot(.36, .933)                # the cup's axis in the hand; its middle lies towards the hand's +x
turn = np.column_stack([[1, 0, 0], np.cross(up, [1, 0, 0]), up])
middle = np.array([.0333, .012, 0])-(HIGH-RIM)*up
hand = quat_mat(start[3:7])
CENTRE, YAW = np.array([.0015, .291]), 94.
lean = np.radians(-12)                                            # the picture leans back on its strut
stand = np.array([[1, 0, 0], [0, np.sin(-lean), -np.cos(lean)], [0, np.cos(lean), np.sin(-lean)]])
facing = np.array([[.82, -.57, 0], [.57, .82, 0], [0, 0, 1]])
facing /= np.linalg.norm(facing[0])

scene = dict(
    title='Put the cup into the storage basket', task='hifi3_put_the_cup_into_the_storage_box', exposure=.8, holding=.0135,
    objects=[
        dict(name='cup', model='low_cup', at=(start[:3]+hand @ middle).tolist(), quat=mat_quat(hand @ turn).tolist(), mass=.10, friction=.6),
        dict(name='basket', model='cream_basket', at=[*CENTRE, .0002], yaw=YAW, mass=.45, friction=.5),
        dict(name='table', model=('white_leg_table', dict(width=1.20, depth=.80, height=.74)), at=[.21, .035, 0], yaw=4),
        dict(name='picture', model='stag_frame', at=[-.285, .655, .1130], quat=mat_quat(facing @ stand).tolist()),
        dict(name='flask', model='travel_mug', at=[-.18, .725, 0], yaw=30),
        dict(name='chair', model='office_chair', at=[-1.05, 1.25, -.74], yaw=60),
        dict(name='bench', model='work_bench', at=[-1.75, .35, -.74], yaw=90),
        dict(name='room', model=('storage_hall', dict(x0=-2.4, x1=2.2, y0=-2.2, y1=2.0, h=2.5)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.46, -.34, .58), target=(-.02, .30, .05), fov=54), dict(eye=(-.34, .02, .52), target=(.0, .30, .06), fov=52)],
)


def success(r):
    p, b = r.points('cup', 'basket'), r.track('basket')
    return dict(in_basket=np.abs(p[:, 0]).max() < .180 and np.abs(p[:, 1]).max() < .118 and -.004 < p[:, 2].min() < .012, upright=settled(r, 'cup'),
                basket_stays=np.linalg.norm(b[-1]-b[0]) < .08 and r.tilt('basket') < 30, still=r.speed('cup') < .02 and r.speed('basket') < .02, released=r.distance('hand', 'cup') > .10)
