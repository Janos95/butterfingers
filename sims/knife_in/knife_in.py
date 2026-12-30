"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0111/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=15904.960,15915.200 | 15904.960–15915.200 s | Licence: CC BY 4.0

Put the yellow cutter into the open drawer of the organizer. Recording: hifi_put_the_utility_knife_into_the_organizer.

The hand starts with the cutter between its fingers, its wide face towards the wrist camera, brings it over the open drawer, turns down until the cutter
lies nearly level above the drawer's floor, opens at 7.3 s and leaves. Measured in the wrist video: the organizer's place, how far the drawer stands open
(11 cm), the table's height (to 5 mm) and how the cutter lies in the hand (to 3 mm). It is the same cutter as in knife_put, the organizer the one of organizer_open.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.success import settled
from tools.run import SIMS

WIDTH, OPEN, YAW = .0168, .1115, 11.3
PLACE = np.array([.002, .230, 0])                            # the organizer: middle of the closed drawer's face
IN_HAND = np.array([0, .022, -.0115])                        # the cutter's underside at its middle: nose along the hand's y, face towards the wrist
hand = np.load(SIMS/'knife_in/knife_in.npz')['initial_hand'].astype(float)
H = quat_mat(hand[3:7]/np.linalg.norm(hand[3:7]))

ORANGE = (.80, .27, .085)
TABLE = -20.                                                 # direction of the table's near edge
a, b = np.cos(np.radians(TABLE)), np.sin(np.radians(TABLE))
at = lambda x, y, z=0: [-.10+a*x-b*y, .055+b*x+a*y, z]       # along the table's near edge from its middle, and away from the wearer

scene = dict(
    title='Put the utility knife into the organizer', task='hifi_put_the_utility_knife_into_the_organizer', exposure=.6, holding=WIDTH+.0002,
    objects=[
        dict(name='knife', model=('snap_cutter', dict(width=WIDTH)), at=(hand[:3]+H @ IN_HAND).tolist(), quat=mat_quat(H).tolist(), mass=.035, friction=.6),
        dict(name='organizer', model=('drawer_organizer', dict(shell=ORANGE, tray=ORANGE, knob=.0165)), at=PLACE.tolist(), yaw=YAW,
             joints={'drawer': dict(mass=.16, damping=2, friction=.6, mu=.6, q0=OPEN)}),
        dict(name='table', model=('bow_table', dict(width=1.15, depth=.86, bow=(.02, .02))), at=at(0, .60), yaw=TABLE+90),
        dict(name='cards', model='card_stand', at=[-.195, .165, 0], yaw=30),
        dict(name='flowers', model=('vase', dict(height=.095, blossoms=13, rgb=(.86, .55, .45), petals=(.62, .70, .90))), at=[.300, .215, 0]),
        dict(name='chair', model='office_chair', at=at(-.80, 1.25, -.74), yaw=TABLE+60),
        dict(name='desk_2', model=('white_desk', dict(size=(1.2, .6))), at=at(-1.75, .55), yaw=TABLE+80),
        dict(name='room', model=('storage_hall', dict(floor='planks', x0=-2.6, x1=.95, y0=-2.2, y1=2.0, right='glass', back='plain')), at=[0, 0, 0], yaw=TABLE),
    ],
    views=[dict(eye=(.40, -.24, .42), target=(.02, .16, .04), fov=50), dict(eye=(-.36, -.14, .36), target=(.02, .16, .04), fov=50)],
)


def success(r):
    p, d = r.points('knife', 'organizer/drawer'), r.points('organizer/drawer', 'organizer/drawer')
    lo, hi = d.min(0), d.max(0)
    return dict(set_down=r.falls('knife') < 1.3,
                in_drawer=bool((p > lo-.001).all() and (p[:, :2] < hi[:2]+.001).all() and p[:, 2].max() < hi[2]), flat=settled(r, 'knife'), still=r.speed('knife') < .02,
                released=np.linalg.norm(r.points('knife')-r.frame('hand')[1], axis=1).min() > .05)
