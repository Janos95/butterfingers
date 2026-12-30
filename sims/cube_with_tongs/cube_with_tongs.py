"""Source: https://huggingface.co/datasets/kelvin34501/OakInk-v2 (dataset) | 91.1–103.2 s | Licence: CC BY-SA 4.0

With the bamboo tongs take one white cube out of the full dish and drop it into the blue cup.

Recording: OakInk-v2 (CC BY-SA 4.0, share alike), scene_01__A005++seq__29266..., pictures 10936 to 12389: a hand; the path is ours. Places, turns and sizes from the data set's tracking and scans (1 mm), the ten cubes fitted in two pictures (1.5 pixels, edge 29.5 mm).
Guesses: spring of the bamboo (1.25 N m a radian: some 10 N at each leg 40 mm from the bend to shut the tips), weights, friction.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, loose

CUBE, FLOOR = .0295, .0104                                # edge; floor of the dish, as in models/mug_shelf.py
DISH, CUP = (-.5328, .0778), (-.0882, -.1557)
# x, y, z and turn of the ten cubes, come to rest in the dish (five at a time); before: the middles and turns fitted in the pictures, moved by up to .7 mm
CUBES = [
    [-0.4913, 0.11898, 0.02669, 0.05809, -0.00952, -0.13872, 0.98858],
    [-0.52217, 0.1294, 0.02564, 0.01879, -0.00299, -0.17385, 0.98459],
    [-0.55451, 0.13106, 0.02662, 0.05035, -0.00327, -0.19814, 0.97888],
    [-0.5136, 0.0784, 0.0251, -1e-05, -0.0, 0.34284, 0.93939],
    [-0.553, 0.077, 0.0251, -1e-05, -0.0, 0.17967, 0.98373],
    [-0.57803, 0.10143, 0.02571, 0.00871, 0.01263, 0.19814, 0.98005],
    [-0.54085, 0.04238, 0.02514, -0.00046, 0.00091, 0.28518, 0.95847],
    [-0.56745, 0.02806, 0.02695, -0.05019, 0.0087, 0.28829, 0.95619],
    [-0.58876, 0.05804, 0.02648, -0.01146, 0.04946, 0.23528, 0.9706],
    [-0.49362, 0.05253, 0.02529, 0.00191, -0.00429, -0.37473, 0.92712],
]
turn = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
LIE = turn(np.radians(91.))@np.diag([1., -1, -1])         # tongs on the table: legs away from the person, the half that bears the joint on the left

scene = dict(
    title='Use the bamboo tongs to put exactly one white cube in the upright blue cup without grasping the cube directly. Leave the cup in its place and release the cube.',
    task='cube_with_tongs', exposure=.45,
    objects=[
        dict(name='tongs', model='bamboo_tongs', at=[.4730, -.3380, .0127], quat=np.round(mat_quat(LIE), 6).tolist(), **loose('wood', .027),
             joints=dict(leg=dict(mass=.027, friction=.002, damping=.004, mu=MU['wood'], stiffness=1.25, rest=0.))),
        *[dict(name=f'cube_{k}', model='white_cube', at=c[:3], quat=c[3:], **loose('plastic', .012)) for k, c in enumerate(CUBES)],
        dict(name='dish', model='shallow_dish', at=[*DISH, .0001], **loose('glaze', .42)),
        dict(name='mat', model='tongs_mat', at=[.005, -.115, 0], yaw=-2),
        dict(name='cup', model='beaker', at=[*CUP, .0016], **loose('plastic', .115)),
        dict(name='white_jar', model='tongs_jar', at=[-.3325, -.2020, .0001]),
        dict(name='grey_jar', model=('tongs_jar', dict(r=.0525, h=.136, neck=.0495, look='grey')), at=[-.0399, .1190, .0001]),
        dict(name='orange_mug', model=('tongs_pot', dict(r=.0416, h=.0965, rgb=(.92, .25, .12), handle=True)), at=[.4471, .1025, .0001], yaw=95),
        dict(name='red_mug', model=('tongs_pot', dict(r=.044, h=.090, rgb=(.80, .05, .08), stick=32)), at=[.300, .150, .0001], yaw=-50),
        dict(name='orange_pot', model=('tongs_pot', dict(r=.040, h=.085, rgb=(.95, .42, .05), stick=38)), at=[.150, .165, .0001], yaw=10),
        dict(name='table', model='tongs_table', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.5, x1=2.4, y0=-2.6, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.81]),
    ],
    views=[dict(eye=(-.15, -.80, .75), target=(-.12, -.02, .03), fov=62), dict(eye=(-.85, -.28, .35), target=(-.45, .05, .03), fov=45)],
)


def success(r):
    where = np.array([r.local(r.frame(f'cube_{k}')[1], 'cup') for k in range(10)])
    n = np.flatnonzero((np.hypot(where[:, 0], where[:, 1]) < .030) & (where[:, 2] > .034) & (where[:, 2] < .098))
    k = int(n[0]) if len(n) else 0
    hand = r.e.names.index('hand')
    from engine.compile import quat_mat
    p = np.array([quat_mat(q/np.linalg.norm(q)).T@(x-h) for x, h, q in zip(r.track(f'cube_{k}')[::4], r.track('hand')[::4], r.states[::4, hand, 3:7])])          # the cube as seen from the hand
    # The cube must actually travel between the two long legs, above the dish.
    from engine.franka import matrix
    def tip(body, point):
        m = matrix(r.states[::4, r.index(body)])
        return m[:, :3, 3] + m[:, :3, :3] @ point
    cube = r.track(f'cube_{k}')[::4]
    a = tip('tongs', [.368, -.0465, 0])
    b = tip('tongs/leg', [.368, .0877, 0])
    carried = ((cube[:, 2] > .065) & (np.linalg.norm(a-cube, axis=1) < .040)
               & (np.linalg.norm(b-cube, axis=1) < .040))
    return dict(carried_by_tongs=bool(carried.any()), one_cube_in_cup=len(n) == 1, cup_stands=r.tilt('cup') < 5, cup_in_place=bool(np.linalg.norm(r.frame('cup')[1][:2]-CUP) < .08), cube_at_rest=r.speed(f'cube_{k}') < .03,
                never_in_the_gripper=bool((np.linalg.norm(p, axis=1) > .055).all()), let_go=bool(min(np.linalg.norm(t[-1]-cube[-1]) for t in (a,b)) > .035))
