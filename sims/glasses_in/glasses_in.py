"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0123/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=17030.360,17038.920 | 17030.360–17038.920 s | Licence: CC BY 4.0

Put the glasses into their case. Recording: hifi2_put_the_glasses_into_the_case.

The hand holds the folded glasses by their two wire arms from the start, at a gap of 3.4 mm above the closed jaws (they close empty at the
end, and read .0506 rad then). At 6.25 s the glasses lie on the case's floor: their place there, carried back with the hand, is their place at the
start. The near corner of the case, seen from four sides, gives its place and the table's height to about 4 mm; its width is 1 cm uncertain.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

DOWN, YAW = 6.25, 45.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
upright = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
goals = np.load(SIMS/'glasses_in/glasses_in.npz')['source_goals'][:, 0]
first, down = goals[0], goals[round(DOWN*100)]
turn = quat_mat(first[3:7]) @ quat_mat(down[3:7]).T
PLACE = np.r_[down[:2], .0029]+upright @ [0, -.003, 0]      # the glasses at DOWN seconds


scene = dict(
    title='Put the glasses into the case', task='hifi2_put_the_glasses_into_the_case', exposure=1.35, holding=.0034,
    objects=[
        dict(name='glasses', model=('wire_glasses', dict(beside=.0013, low=.0147, tip=(.80, .80, .78))), at=(first[:3]+turn @ (PLACE-down[:3])).tolist(), quat=mat_quat(turn @ upright).tolist(), mass=.020, friction=.5),
        dict(name='case', model='box_case', at=[*(down[:2]+(upright @ [-.0035, -.0075, 0])[:2]), 0], yaw=YAW, mass=.09, friction=.6),
        dict(name='table', model=('table', dict(x0=0, x1=.80, y0=-.47, y1=0, white=True)), at=[-.140, .845, 0], yaw=-17),
        dict(name='flowers', model=('flower_pot', dict(r=.040, height=.060, blooms=13, bloom=.024, spread=.085, petal=(.90, .74, .84), eye=(.52, .20, .46), petals=5)), at=[.230, .642, 0]),
        dict(name='bin', model=('flip_bin', dict(size=(.22, .28, .44), rgb=(.74, .05, .06))), at=[-.509, .825, -.74], yaw=-17),
        dict(name='fan', model='stand_fan', at=[-1.183, .921, -.74], yaw=60),
        dict(name='room', model=('brick_corner', dict(x0=-2.0, y1=.79)), at=[0, 0, 0], yaw=-17),
    ],
    views=[dict(eye=(.40, .02, .36), target=(.06, .52, .06), fov=54), dict(eye=(-.36, .20, .34), target=(.06, .50, .06), fov=54)],
)


def success(r):
    p = r.local(r.points('glasses'), 'case')
    return dict(set_down=r.falls('glasses') < 1.3,
                in_the_case=bool((abs(p[:, 0]) < .030).all() and (abs(p[:, 1]) < .075).all() and -.003 < p[:, 2].min() < .008), still=r.speed('glasses') < .02,
                released=r.distance('hand', 'glasses') > .15, case_stays=r.tilt('case') < 30 and np.linalg.norm(r.track('case')[-1]-r.track('case')[0]) < .10)
