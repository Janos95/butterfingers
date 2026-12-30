"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0122/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=13092.880,13104.480 | 13092.880–13104.480 s | Licence: CC BY 4.0

Stand the glass mug under the hot tap of the water dispenser. Recording: hifi_place_the_cup_under_the_water_outlet, TABLE_Z 1.11.

The hand holds the mug by its broad handle from the start. The size of the mug and its place in the hand come from the outline of its rim
in the wrist image, its height and the floor of the niche from three images after the hand let go. z = 0 is the floor of the niche.
In the video the handle lies in the hollow behind the pads, whose tips are closed behind it. These jaws have a hole there, so they hold the handle by its
two edges, 27 mm open, and the mug sits 9 mm further from the palm.
The renderer has no clear glass: the wrist camera looks into an opaque mug until it is let go, where the video shows the dispenser through it.
Guesses: a light mug (.25 kg) and friction .6; with .36 kg and .4 it swings down in the jaws."""
import numpy as np

from engine.compile import mat_quat, quat_mat
from tools.run import SIMS

FOOT, AXIS = np.array([0, .0195, -.085]), np.array([0, .428, .904])      # in the hand: middle of the mug's foot, the mug's axis
hand = np.load(SIMS/'cup_outlet/cup_outlet.npz')['initial_hand']
R = quat_mat(hand[3:7])
z = AXIS/np.linalg.norm(AXIS)
x = np.cross([1., 0, 0], z)                              # its handle, towards the back of the hand
mug = R @ np.column_stack([x, np.cross(z, x), z])

scene = dict(
    title='Place the cup under the water outlet', task='hifi_place_the_cup_under_the_water_outlet', exposure=1.0, holding=.0284,
    objects=[
        dict(name='mug', model='glass_mug', at=(hand[:3]+R @ FOOT).tolist(), quat=mat_quat(mug).tolist(), mass=.25, friction=.6),
        dict(name='dispenser', model='tap_niche', at=[.082, .290, 0], yaw=-3),
        dict(name='chair', model='office_chair', at=[-.85, .45, -.47], yaw=60),
        dict(name='room', model=('loft', dict(x0=-3.2, x1=2.2, y0=-3.0, y1=.78, floor='grey', back='windows', left='brick')), at=[0, 0, -.47], yaw=-3),
    ],
    views=[dict(eye=(.62, -.38, .42), target=(.06, .26, .10), fov=56), dict(eye=(-.42, -.36, .40), target=(.06, .30, .12), fov=56)],
)


def success(r):
    p, q = r.frame('mug')[1], r.points('mug')
    return dict(under_tap=((p[0]-.030)**2+(p[1]-.345)**2)**.5 < .035 and abs(q[:, 2].min()) < .004, upright=r.tilt('mug') < 3, still=r.speed('mug') < .02,
                hand_clear=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .05, put_softly=r.falls('mug') < 1.3)
