"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0271/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=12533.800,12545.200 | 12533.800–12545.200 s | Licence: CC BY 4.0

Put the brush down beside the bathtub. Recording: hifi3_put_the_brush_beside_the_bathtub.

The hand holds a white brush by the slab of its handle, sets its fluffy pad on the window sill next to a green tub and lets go at 7.1 s. The place of the
handle in the hand comes from its width in the wrist video; seen that way its top is level to a millimetre when it is put down. z = 0 is the sill.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

goals = np.load(SIMS/'brush_down/brush_down.npz')['source_goals'][:, 0]
start, down = goals[0], goals[692]                       # the brush stands level in the hand when it touches down
turn = quat_mat(start[3:7]) @ quat_mat(down[3:7]).T
yaw = np.radians(-36.6)
level = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
SPOT = np.array([.0410, .2475, .0005])-.00105*quat_mat(down[3:7])[:, 0]          # shifted sideways to the middle between the jaws

A = -35.2                                                # direction of the sill
c, s = np.cos(np.radians(A)), np.sin(np.radians(A))
SILL = .56                                               # height over the floor; it is .33 deep, up to the window's track
at = lambda x, y, z=-SILL: [-.266+c*x-s*y, .369+s*x+c*y, z]          # x along the sill from the pier's corner, y towards the window

scene = dict(
    title='Put the brush down on the white window sill beside the bathtub', task='hifi3_put_the_brush_beside_the_bathtub', exposure=1.0, holding=.0200,
    objects=[
        dict(name='brush', model='fluff_brush', at=(start[:3]+turn @ (SPOT-down[:3])).tolist(), quat=mat_quat(turn @ level).tolist(), mass=.10, friction=.6),
        dict(name='tub', model='bathtub', at=at(.02, -.372), yaw=A+88),
        dict(name='tub_b', model=('apron_tub', dict(length=1.5)), at=at(-.95, -3.0, .02), yaw=A+20),
        dict(name='box', model='carton', at=at(1.15, -.95), yaw=10),
        dict(name='chair', model='office_chair', at=at(-1.25, -1.35), yaw=120),
        dict(name='chair_b', model='padded_chair', at=at(-2.05, -.75), yaw=70),
        dict(name='desk', model='white_desk', at=at(-3.2, -.80, .18), yaw=A+90),
        dict(name='room', model=('bay_room', dict(sill=SILL)), at=at(0, 0), yaw=A),
    ],
    views=[dict(eye=(-.42, -.42, .62), target=(.03, .24, .02), fov=52), dict(eye=(.50, -.30, .46), target=(.02, .25, .02), fov=50)],
)


def success(r):
    b = r.points('brush')
    x, y = c*(b[:, 0]+.266)+s*(b[:, 1]-.369), -s*(b[:, 0]+.266)+c*(b[:, 1]-.369)
    hand = np.linalg.norm(b-r.frame('hand')[1], axis=1).min()
    return dict(on_sill=abs(b[:, 2].min()) < .003 and y.min() > 0 and y.max() < .33 and x.min() > 0 and x.max() < 1.7, upright=settled(r, 'brush'), still=r.speed('brush') < .02,
                released=hand > .05, not_thrown=r.falls('brush') < 1.3, edge_mm=1e3*y.min(), hand_mm=1e3*hand)
