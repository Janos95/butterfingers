"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0038/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17921.320,17927.040 | 17921.320–17927.040 s | Licence: CC BY 4.0

Put down the glasses case. Recording: hifi3_put_down_the_glasses_case.

The hand holds the case from the start. At 3.1 s it stands on the cloth, flat, across the jaws: its place there, carried back with the hand,
is its place at the start. The jaws hold it at a gap of 69.7 mm, press down to 67 mm, and let go at 70.1 mm while the hand already
rises; so the case is as wide as the jaws' rubber faces stand apart at 69.8 mm. Its length comes from the wrist images, to about 1 cm.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

YAW, PLACE = 32.3, np.array([.0265, .2225, .0006])        # on the cloth at DOWN seconds
DOWN = 3.1
goals = np.load(SIMS/'glasses_case_down/glasses_case_down.npz')['source_goals'][:, 0]
a, first, down = np.radians(YAW), goals[0], goals[round(DOWN*100)]
turn = quat_mat(first[3:7]) @ quat_mat(down[3:7]).T
upright = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

scene = dict(
    title='Put down the glasses case', task='hifi3_put_down_the_glasses_case', exposure=1.4, holding=.0697,
    objects=[
        dict(name='case', model='cream_case', at=(first[:3]+turn @ (PLACE-down[:3])).tolist(), quat=mat_quat(turn @ upright).tolist(), mass=.09, friction=.6),
        dict(name='table', model='bunny_table', at=[.036, .350, 0], yaw=35),
        dict(name='wood', model=('table', dict(x0=-.25, x1=.25, y0=-.34, y1=.34)), at=[.60, .745, 0], yaw=35),
        dict(name='sprig', model='leaf_sprig', at=[.105, .265, 0], yaw=-28),
        dict(name='pot', model=('leafy_plant', dict(r=.030, height=.045)), at=[-.110, .540, 0]),
        dict(name='box', model=('block', dict(size=(.07, .16, .09), rgb=(.86, .88, .90))), at=[.52, .47, .0452], yaw=30),
        dict(name='chair_a', model='chair', at=[-1.25, 1.45, -.74], yaw=30),
        dict(name='chair_b', model='chair', at=[-.626, 1.793, -.74], yaw=10),
        dict(name='room', model=('room', dict(floor='planks', rack=False)), at=[.2, -.6, 0], yaw=-20),
    ],
    views=[dict(eye=(.60, -.30, .50), target=(.04, .26, .05), fov=58), dict(eye=(-.42, -.18, .34), target=(.05, .25, .05), fov=56)],
)


def success(r):
    return dict(set_down=r.falls('case') < 1.3,
                on_the_cloth=abs(r.points('case')[:, 2].min()) < .003, flat=settled(r, 'case'), still=r.speed('case') < .02, released=r.distance('hand', 'case') > .15)
