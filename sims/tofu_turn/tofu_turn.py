"""Source: https://epic-kitchens.github.io/2024 (dataset) | 57.9–78.2 s | Licence: CC BY-NC 4.0

Turn five pieces of tofu with a spatula so all nine pieces rest brown side up in the pan.

EPIC-KITCHENS-100, video P04_111, 57.9–78.2 s, CC BY-NC 4.0.

The cook sometimes steadies a piece against the pan wall with a finger. The simulation uses one arm,
with the spatula already in its grip. It includes 9 of the 29 pieces in the video, keeping the five
flat white pieces and the four nearest brown ones. It omits the sixth white piece, which stands on
edge against the wall. The pan is fixed. The tofu is stiff and sticks to neither pan nor spatula.

Assuming a 280 mm rim diameter gives a 230 mm pan floor, 30 × 27 × 10.5 mm pieces and a 95 × 53 mm
blade. Positions estimated from the video were adjusted by up to 5 mm to avoid overlap. The 45 mm wall
height, 20° blade bend, masses (about 8 g per piece and 70 g for the spatula) and friction are estimates.

The Franka tilts the spatula to catch one piece at a time with the low corner of the blade. It pushes
the piece against the sloping wall until it tips back onto the blade, then lowers the blade and slides
the piece off. The four pieces that started brown side up stay that way.

The scripted path passed from reset. Four more replays from reset passed with every hand target
shifted by ±0.02 mm along x or y, one axis and direction per replay.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import MU, loose
from sims.pancake_flip.pancake_flip import towards

BASE, RIM, FOOT, HIGH = .005, .140, .115, .050           # pan: thickness of its floor, radius of rim and of the flat floor, height
FLOOR = .0003+BASE
A, B, H = .030, .027, .0105                              # a piece
# middle (mm from the pan's) and turn (degrees) of every piece, read from the video at 57.9 s (the white ones) and 78.2 s (the brown ones), against the pan's rim
WHITE = [(-81.1, 52.9, 62), (-95.9, 22.4, 77), (-65.5, 19.8, 68), (-97.3, -12.2, 95), (-86.5, -44.7, 112)]
BROWN = [(-52.1, 72.7, 40), (-37.7, 41.6, 65), (-28.0, -28.0, 35), (-62.2, -69.8, 135)]
START = np.array([.200, -.130, .200]), towards(150, 32)


def _pieces():
    down = np.diag([1., -1., -1.])                       # brown side below
    for name, rows, R in (('white', WHITE, down), ('brown', BROWN, np.eye(3))):
        for i, (x, y, turn) in enumerate(rows, 1):
            c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
            yield dict(name=f'{name}_{i}', model='flip_tofu', at=[x/1e3, y/1e3, FLOOR+H/2+.0002], quat=mat_quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ R).tolist(), **loose('food', .0081, glide=.2))


scene = dict(
    title='Turn over all the white pieces of tofu in the pan with the spatula, so that every piece in the pan shows its brown side', task='epic_P04_111', exposure=.45, holding=.018,
    objects=[
        dict(name='spatula', model='spade', at=START[0].tolist(), quat=mat_quat(START[1]).tolist(), **loose('rubber', .070)),
        *_pieces(),
        dict(name='pan', model='tofu_pan', at=[0, 0, .0003]),
        dict(name='jar', model='sauce_jar', at=[-.150, .165, 0]),
        dict(name='kitchen', model='plate_hob', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.10, -.36, .48), target=(-.01, -.01, .02), fov=45), dict(eye=(-.35, -.30, .42), target=(-.01, 0, .02), fov=45)],
)


def demo():
    from tools.run import SIMS
    return np.load(SIMS/'tofu_turn/tofu_turn.npz')['source_goals']


def success(r):
    from engine.success import in_hand
    out = {}
    names = [o['name'] for o in scene['objects'] if o['name'][:5] in ('white', 'brown')]
    P = {n: r.points(n) for n in names}
    tilt = {n: r.tilt(n) for n in names}                 # of the brown side from straight up
    out['every_piece_brown_side_up'] = all(t < 25 for t in tilt.values())
    out['all_in_pan'] = all(np.hypot(p[:, 0], p[:, 1]).max() < RIM and p[:, 2].min() < FLOOR+.020 for p in P.values())
    out['with_spatula'] = in_hand(r, 'white_1') < .02
    out['still'] = all(r.speed(n) < .03 for n in names)
    out['turned'] = sum(tilt[n] < 25 for n in names if n[0] == 'w')
    return out
