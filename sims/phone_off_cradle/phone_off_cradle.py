"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0084/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=5711.400,5723.040 | 5711.400–5723.040 s | Licence: CC BY 4.0

Take the handset off the white telephone on the small round table. Recording: hifi4_pick_up_the_phone_handset__0084_382, right hand, TABLE_Z .922.

The wearer walks up (to 4.6 s), the open jaws come down between the book and the telephone (6.2 s), close on the handset's sides (7.8 s, 51 mm), lift it 41 cm and hold it (10.5 s).

Measured together from wrist and head frames (keys, corners of phone, book and display; .4 px): places within about 5 mm, turn of the phone within 1 degree. The height of the table was then
raised by 3 mm, where the open jaws no longer press on the phone. Width of the handset: the jaws' 51 mm. Guessed: its height, both masses, what lies behind the table (the shelf is a white
desk). The telephone is fixed. The coiled cord is a smooth one that does not stretch, laid in loops so that it is long enough. The book's gold crest is missing.
ready --physics: DOUBTFUL only for the width, 52.8 mm between the jaws where the glove read 50.7; all else passes. The second recording (0362) fails: that hand does not lift the handset.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU

YAW, SLOPE, AT, FRONT = 21.7, 12., np.array([.0709, .1192]), .018
a, b = np.radians(YAW), np.radians(SLOPE)
turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
lie = turn @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
spot = lambda x, y, z: (np.array([*AT, 0])+turn @ [x, y, z]).tolist()           # in the telephone's axes, upright
face = lambda x, y, z: (np.array([*AT, FRONT])+lie @ [x, y, z]).tolist()        # on its sloping face
flat = lambda x, y: [x, y, .0044]

scene = dict(
    title='Pick up the phone handset', task='hifi4_pick_up_the_phone_handset__0084_382', exposure=1.0,
    objects=[
        dict(name='handset', model=('slim_handset', dict(length=.1815, wide=.0514, high=.036)), at=face(.0305, .0058, -.0069), quat=mat_quat(lie).tolist(), mass=.15, friction=MU['plastic']),
        dict(name='phone', model=('cradle_phone', dict(width=.150, depth=.193, slope=SLOPE, front=FRONT, split=.0610)), at=[*AT.tolist(), 0], yaw=YAW),
        dict(name='book', model=('old_book', dict(size=(.135, .221, .042), cover=(.42, .02, .03))), at=[-.093, .188, 0], yaw=44),
        dict(name='table', model=('white_round_table', dict(r=.212)), at=[.018, .222, 0]),
        dict(name='chair', model='side_chair', at=[-.60, .24, -.72], yaw=100),
        dict(name='shelf', model=('white_desk', dict(size=(1.60, .70), height=.55)), at=[-.22, 1.12, -.17], yaw=26),
        dict(name='room', model=('loft', dict(x0=-2.0, x1=2.6, y0=-2.4, y1=3.6, floor='epoxy', back='brick', left='white', right='windows')), at=[0, 0, -.72], yaw=0),
    ],
    cables=[dict(name='cord', radius=.0042, density=.06, EI=1e-6, friction=MU['plastic'], step=.012, rgb=(.86, .85, .82),
                 start=dict(to='world', at=spot(-.004, .026, .011), dir=(-turn[:, 0]).tolist()), end=dict(to='handset', at=[0, -.010, .016], dir=[0, -1, 0]),
                 points=[spot(-.022, .022, .008)]+[flat(*p) for p in ((.018, .090), (.005, .050), (.030, .024), (.058, .032), (.052, .065), (.060, .090), (.080, .078), (.086, .045), (.106, .045), (.116, .075))]+[spot(.034, -.018, .015)])],
    views=[dict(eye=(.62, -.30, .50), target=(.06, .20, .08), fov=50), dict(eye=(-.52, -.32, .50), target=(.06, .20, .08), fov=50)],
)


def success(r):
    h = r.points('handset')
    held = np.array([r.local(r.frame('handset', -k)[1], 'hand', -k) for k in range(1, 50, 7)])       # the last half second
    return dict(lifted=h[:, 2].min()-r.points('handset', i=0)[:, 2].min() > .05, in_hand=np.linalg.norm(h-r.frame('hand')[1], axis=1).min() < .05 and np.ptp(held, axis=0).max() < .01, still=r.speed('handset') < .05,
                lowest_mm=1e3*h[:, 2].min())
