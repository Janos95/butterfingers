"""Source: https://modelscope.cn/datasets/X-Humanoid/RoboMIND2.0-Agilex (dataset) | 6–15 s | Licence: Apache-2.0

Push the heel of one slipper under the strap of the other. RoboMIND 2.0 Agilex (X-Humanoid), insert_blue_slippers_together_front_up, episode 0330_135623 (Apache 2.0).

TWO ARMS. Two equal foam slippers lie heel to heel. Each hand grips one by its curled-up toe, the right heel is slid under the left strap until it sticks there, both are laid down as a pair.
The heel (76 wide, 25 high) passes the rear opening of the strap (81 wide at that height) with about 3 mm on each side and wedges some 85 mm further in, under the front of the strap. The strap hides the heel
on its way; only near the end the left wrist camera sees its edge through the front opening. The hands hold 26 cm away from that spot.

Measured in the outside camera (with its depth) and the wrist cameras, +-6 %: length 268, ball 102 wide, heel 75, sole 25 thick, crest of the strap 73 above the table at its rear and 58 at its front edge, strap wall 4, windows,
the rim around the footbed, the curl of the toe. The width of the strap's opening is set so that the heel goes in as far as in the film without being stretched.
STAND-IN: the slippers are stiff (in the film foam that gives a little; nobody sees it stretch), so the heel stops at 190 mm from the other heel instead of about 200. Grooves of the footbed are left out. The film's right slipper is
gripped by the same place. Weight 110 g and friction are guesses.
Tried: 10 mm beside, 6 degrees askew and 10 mm too high still find their way in; 12 degrees askew or toe up wedges at 171 mm (counts, from 165 on); 20 mm beside, 20 mm too high (jams or goes over the strap) and 40 mm short fail.
THE PATH IS OURS: the film has the arms' joints but no usable poses of the hands.
"""
from pathlib import Path

import numpy as np

from engine.materials import loose
SIMS = Path(__file__).parent

scene = dict(
    title='Push the heel of the right slipper under the strap of the left slipper as far as it goes, so that the two stay stuck together, lay the pair down on the table with the left slipper flat and let go with both hands', task='slipper_in_slipper', hands=2, head=[0, -.55, .65], exposure=.9,
    objects=[
        dict(name='left_slipper', model='slipper', at=[-.045, .020, .0022], quat=[-.00893, -.00022, .99962, -.02619], **loose('rubber', .110)),
        dict(name='right_slipper', model=('slipper', dict(left=-1)), at=[.045, -.045, .0021], quat=[.00022, .00851, -.02624, .99962], **loose('rubber', .110)),
        dict(name='table', model=('stool_plain_table', dict(size=(1.0, .7), top=(.17, .19, .21), rough=.3)), at=[0, 0, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.02, -.78, .44), target=(-.02, 0, .05), fov=45), dict(eye=(0, -.50, .10), target=(0, 0, .04), fov=45)],
)


def success(r):
    L, a = r.frame('left_slipper', -1); R, b = r.frame('right_slipper', -1)
    p, x = L.T@(b-a), L.T@R[:, 0]                              # the right slipper's heel and its length in the left one's frame: heel at 0, strap from 106 (at the crest 133) to 222 mm
    free = min(np.linalg.norm(r.points(s, h), axis=1).min() for s in ('left_slipper', 'right_slipper') for h in ('hand', 'hand2'))
    return dict(under_the_strap=bool(.133 < p[0] < .215 and abs(p[1]) < .020 and .008 < p[2] < .036 and x[0] < -.9), all_the_way=bool(p[0] > .165), heel_mm=1e3*p[0],
                left_flat=r.tilt('left_slipper') < 5 and abs(a[2]) < .008, right_on_top=r.points('right_slipper')[:, 2].min() > .008,
                still=max(r.speed('left_slipper'), r.speed('right_slipper')) < .03, released=bool(free > .01))
