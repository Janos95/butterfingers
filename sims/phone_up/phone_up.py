"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0388/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=8579.680,8584.000 | 8579.680–8584.000 s | Licence: CC BY 4.0

Pick up the phone handset. Recording: hifi4_pick_up_the_phone_handset__0388_569, right hand, TABLE_Z .752.

The hand comes from the front right, reaches over the handset (0.8 s), sinks around it (1.6 s), closes at 1.8 s, lifts it off its cradle and holds it up in front of the wearer.

Measured together from wrist and head frames (display, keys, corners of phone, carton and table; about 1 px): places within about 5 mm, turn within 1 degree. The handset then lies 4 mm further
right in its cradle than measured: there the open jaws pass on both sides of it, as in the video, instead of landing on it. Its width (57 mm) comes from the jaws: the video shows them on both sides
of it already at 62 mm and 13 degrees askew, and it does not turn in the hand afterwards; at the end the glove reads 54 mm, its fingers bent. Guessed: the handset's height, both masses. The telephone
is fixed. The coiled cord is a smooth one that does not stretch, laid in a loop so that it is long enough. The people and the far tables of the room are missing.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU

YAW, SLOPE, AT, FRONT = -13.5, 12., np.array([.1495, .1514]), .020
a, b = np.radians(YAW), np.radians(SLOPE)
turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
lie = turn @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
spot = lambda x, y, z: (np.array([*AT, 0])+turn @ [x, y, z]).tolist()           # in the telephone's axes, upright
face = lambda x, y, z: (np.array([*AT, FRONT])+lie @ [x, y, z]).tolist()        # on its sloping face

scene = dict(
    title='Pick up the phone handset', task='hifi4_pick_up_the_phone_handset__0388_569', exposure=1.1,
    objects=[
        dict(name='handset', model=('slim_handset', dict(wide=.0570, high=.044, back=4.5)), at=face(.0360, .0058, -.0069), quat=mat_quat(lie).tolist(), mass=.16, friction=MU['plastic']),
        dict(name='phone', model=('cradle_phone', dict(slope=SLOPE, front=FRONT)), at=[*AT.tolist(), 0], yaw=YAW),
        dict(name='table', model='blue_table', at=[.163, .475, 0], yaw=YAW),
        dict(name='flowers', model=('flower_pot', dict(r=.058, height=.082, blooms=17, bloom=.022, spread=.075, petal=(.86, .30, .38), eye=(.92, .78, .30), pot=(.86, .86, .76))), at=[.185, .468, 0], yaw=20),
        dict(name='bottle', model=('water_bottle', dict(rgb=(.80, .87, .86), label=(.10, .42, .38))), at=[-.126, .528, 0]),
        dict(name='bottle2', model=('water_bottle', dict(rgb=(.80, .87, .86), label=(.72, .82, .66))), at=[-.055, .524, 0], yaw=80),
        dict(name='carton', model='drink_carton', at=[.448, .416, 0], yaw=-14),
        dict(name='chair', model='office_chair', at=[-.42, .85, -.74], yaw=70),
        dict(name='chair2', model='office_chair', at=[.45, 1.55, -.74], yaw=-10),
        dict(name='desk', model='white_desk', at=[1.35, .30, 0], yaw=72),
        dict(name='room', model=('loft', dict(x0=-1.9, x1=2.1, y0=-2.4, y1=4.6, floor='planks', back='white', left='white', right='brick')), at=[0, 0, -.74], yaw=0),
    ],
    cables=[dict(name='cord', radius=.0042, density=.05, EI=4e-6, friction=MU['plastic'], step=.012, rgb=(.86, .87, .86),
                 start=dict(to='world', at=spot(-.004, .030, .012), dir=(-turn[:, 0]).tolist()), end=dict(to='handset', at=[0, -.010, .016], dir=[0, -1, 0]),
                 points=[spot(*p) for p in ((-.030, .028, .008), (-.062, -.006, .0044), (-.105, -.055, .0044), (-.110, -.100, .0044), (-.075, -.118, .0044), (-.035, -.090, .0044), (-.004, -.045, .006), (.022, -.018, .016))])],
    views=[dict(eye=(.72, -.36, .50), target=(.20, .22, .08), fov=50), dict(eye=(-.42, -.30, .46), target=(.20, .22, .08), fov=50)],
)


def success(r):
    h = r.points('handset')
    held = np.array([r.local(r.frame('handset', -k)[1], 'hand', -k) for k in range(1, 50, 7)])       # the last half second
    return dict(lifted=h[:, 2].min() > .05, in_hand=np.linalg.norm(h-r.frame('hand')[1], axis=1).min() < .05 and np.ptp(held, axis=0).max() < .01, still=r.speed('handset') < .05,
                lowest_mm=1e3*h[:, 2].min())
