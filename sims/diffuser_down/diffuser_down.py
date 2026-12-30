"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0152/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5318.920,5330.120 | 5318.920–5330.120 s | Licence: CC BY 4.0

Put the scent diffuser on the coffee table. The floor is at z = -0.74. Recording: hifi3_put_the_aromatherapy_diffuser_on_the_coffee_table.

The hand holds the jar by its wooden stopper from the start and lets go of it at 7.4 s, pitched down by 55 degrees. Table, jar and the things
beside it were fitted to clicks in the wrist video along the recorded hand path; the height of the table is known to about 10 mm from it and was
set so that the jar touches down at the lowest point of the path.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

TOP = -.320                                              # the table top
goals = np.load(SIMS/'diffuser_down/diffuser_down.npz')['source_goals'][:, 0]
down, start = goals[720], goals[0]                       # the jar stands upright in the hand when it is put down
turn = quat_mat(start[3:7]) @ quat_mat(down[3:7]).T
JAR = np.array([-.0117, .2604, TOP+.0005])               # where it is put down, midway between the jaws
held = start[:3]+turn @ (JAR-down[:3])

scene = dict(
    title='Put the scent diffuser on the coffee table', task='hifi3_put_the_aromatherapy_diffuser_on_the_coffee_table', exposure=.8, holding=.0335,
    objects=[
        dict(name='jar', model=('wood_lid_jar', dict(lid=.0160)), at=held.tolist(), quat=mat_quat(turn).tolist(), mass=.10, friction=.7),
        dict(name='table', model='disc_table', at=[-.062, .358, -.74], yaw=20),
        dict(name='mug', model='travel_mug', at=[-.187, .238, TOP], yaw=25, mass=.30),
        dict(name='planter', model='slant_planter', at=[-.062, .455, TOP], yaw=43, mass=.40),
        dict(name='sofa', model=('striped_sofa', dict(width=1.5)), at=[-.85, .81, -.74], yaw=62),
        dict(name='room', model=('storage_hall', dict(x0=-2.0, x1=2.2, y0=-2.6, y1=1.9, h=2.4, floor='concrete')), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.62, -.52, .42), target=(-.02, .22, -.22), fov=60), dict(eye=(.36, -.10, .02), target=(-.03, .27, -.26), fov=54)],
)


def success(r):
    p, c = r.points('jar'), r.points('jar')[:, :2].mean(0)
    return dict(set_down=r.falls('jar') < 1.3,
                others_stay=np.linalg.norm(r.track('mug')[-1]-r.track('mug')[0]) < .06 and abs(r.tilt('mug')-r.tilt('mug', 0)) < 30,
                on_table=abs(p[:, 2].min()-TOP) < .003, upright=settled(r, 'jar'), within_rim=np.hypot(c[0]+.062, c[1]-.358) < .24, still=r.speed('jar') < .02,
                released=r.distance('hand', 'jar') > .15, mug_stands=r.tilt('mug') < 30, planter_stays=np.linalg.norm(r.track('planter')[-1]-r.track('planter')[0]) < .06 and r.tilt('planter') < 30)
