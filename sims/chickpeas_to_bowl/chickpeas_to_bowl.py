"""Source: https://hd-epic.github.io/ (dataset) | 838–850 s | Licence: CC BY-NC 4.0

Scoop roasted chickpeas off a flat baking tray with a spoon, ten or more into a bowl, none beside. HD-EPIC (CC BY-NC 4.0, NON-COMMERCIAL) P07-20240529-134410, 838 to 850 s: three goes with the spoon, carried to the bowl on the
scales to the right.

The spoon is in the hand from the start, as in the film. The number ten is ours. Sizes by eye: tray 280 x 400 mm with a rim of 18 mm, spoon 195 mm with a bowl of 62 x 42 x 9 mm, bowl 190 mm wide. 156 peas, some darker, lying in loose groups as in the film.
Grains: chickpeas of 9.3 x 7.7 mm made 5 % smaller; at the engine's weight of raw ones, .28 g (roasted ones are lighter, by how much is not known). STAND-INS: the tray's floor is 9 mm thick downwards, a thin one lets peas through when the spoon presses on them; tray and bowl stand fast; the film's bowl is oval and holds peas already, ours is round and empty; no onions, no cloth.
"""
from pathlib import Path

import numpy as np

from engine.compile import mat_quat

FLOOR = .045+.0012                                       # of the tray, inside
TRAY, BOWL = np.array([.500, .075]), np.array([.465, -.340])
GRIP = np.array([.062, 0, .0123])                        # where the hand holds the spoon, in the spoon's frame
LEAN, HELD = 24., 14.                                    # the spoon's nose is down so far at the start; with the nose down by HELD the fingers point straight down
AT = np.array([.420, -.02, .190])                        # the hand at the start
START = Path(__file__).with_name('chickpeas_to_bowl.npz')


def turned(nose, roll=0., yaw=0.):
    """Rotation of the spoon: handle towards the robot, nose down by `nose`, turned about its handle by `roll`, all about the vertical by `yaw` (degrees)."""
    a, b, c = np.radians([nose, roll, yaw])
    Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); X = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]); Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


peas = np.load(START)['start'] if START.exists() else np.zeros((2, 8))
R0 = turned(LEAN)
scene = dict(
    title='Scoop at least ten of the roasted chickpeas from the dark baking tray into the white bowl with the spoon, with none lying anywhere else than in the bowl and on the tray', task='chickpeas_to_bowl', exposure=1., holding=.0117, squeeze=0.,
    objects=[
        dict(name='kitchen', model='pea_kitchen', at=[0, 0, 0]),
        dict(name='tray', model='pea_baking_tray', at=[*TRAY, .045]),
        dict(name='bowl', model='pasta_bowl', at=[*BOWL, .0218]),
        dict(name='spoon', model='pea_table_spoon', at=(AT-R0 @ GRIP).tolist(), quat=mat_quat(R0).tolist(), mass=.045, friction=.35),
        dict(name='room', model=('piggy_room', dict(ground=-.9)), at=[0, 0, 0]),
    ],
    grains=[dict(name=n, grain='chickpea', size=.95, colour=c, start=peas[peas[:, 7] == k, :7]) for k, (n, c) in enumerate((('peas', (.56, .24, .06)), ('dark_peas', (.27, .10, .035))))],
    views=[dict(eye=(.78, -.72, .62), target=(.47, -.06, .04), fov=48)],
)


def success(r):
    p = [r.grains(n) for n in ('peas', 'dark_peas')]
    n, lost = sum(q.inside('bowl') for q in p), sum(q.beside('bowl', 'tray') for q in p)
    return dict(enough=n >= 10, none_beside=lost == 0, still=max(q.still() for q in p) < .003, in_bowl=n, lost=lost)
