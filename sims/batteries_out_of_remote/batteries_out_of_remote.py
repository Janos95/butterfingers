"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val (dataset) | 7–33 s | Licence: Apache-2.0

Lever both AAA cells out of a remote control with a screwdriver. ABC-130k (lerobot/abc_130k_v3_val), episode 875, 7-33 s (Apache-2.0).

In the film (YAM, two arms) one arm holds the black remote, the other works the cells out with a yellow screwdriver; the white remote lies beside it. Here ONE arm has the driver in its hand and the remote lies free on the table:
the forces of levering stay between cell, blade and end wall, so nobody has to hold it.
Hard: the cell stands under the pressure of its coil. The blade goes into the gap of 1.5 mm at the end WITHOUT a coil, presses the cell a little against its coil and goes under it; lifted straight up it falls back in. Which end has the coil is
the other way round for the second cell. Above about 45 degrees the blade slips off: before that the cell has to be led sideways over the wall.
Measured: outlines against the AAA cell in the picture (44.5 x 10.5 mm); the film has 224 pixels only, so +-2 mm: remote 36 x 139 mm. Coil 1.70 N/mm: drawing of the holder MPD BC-AAA. Guesses: depth and walls of the compartment, preload 2 mm,
play at the end 1.5 mm, blade 4 x .6 mm, friction.
The driver lies in the jaws with two of its six flats; on two edges it swung by 3 to 20 mm at the tip in free air.
"""
import numpy as np

from engine.materials import MU

Y0, Y1, CELL, FLOOR, RIM, NUB, FREE = .0165, .0655, .0054, .0060, .0175, .0010, .0035          # as in models/remote_controls.py
AXIS, HALF = FLOOR+.00525, .02225
RIGHT, LEFT = (CELL, Y1-NUB-HALF, AXIS+.0001), (-CELL, Y0+NUB+HALF, AXIS+.0001)
TIP, LEAN = (.030, .115, .060), 0.                       # the screwdriver at the start

# Coil: 1.70 N/mm, drawing of the holder MPD BC-AAA.
coil = dict(mass=.0004, mu=MU['metal'], damping=1.5, friction=0., stiffness=1696.5, rest=0.)
scene = dict(
    title='Get both orange batteries out of the open black remote control with the screwdriver, so that they lie outside its battery compartment', task='abc875_batteries', exposure=.22, holding=.0236,
    objects=[
        dict(name='driver', model='remote_screwdriver', at=list(TIP), mass=.055, friction=.45),
        dict(name='remote', model='black_tv_remote', at=[0, 0, .0002], mass=.085, friction=.35, joints=dict(spring_right=coil, spring_left=coil)),
        dict(name='right_cell', model='remote_cell', at=[RIGHT[0], RIGHT[1], RIGHT[2]+.0002], mass=.0115, friction=.25),
        dict(name='left_cell', model='remote_cell', at=[LEFT[0], LEFT[1], LEFT[2]+.0002], yaw=180, mass=.0115, friction=.25),
        dict(name='white_remote', model='white_tv_remote', at=[.095, -.035, .0002], yaw=-12, mass=.110, friction=.35),
        dict(name='booth', model='grey_booth', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.02, -.42, .36), target=(.0, .03, .0), fov=36), dict(eye=(.13, .17, .11), target=(.0, .045, .015), fov=36)],
)


def out(r, cell):
    """How far the cell's middle is outside the compartment (in the remote's frame): beside it, or lying on top; m."""
    R, t = r.frame('remote')
    p = (r.frame(cell)[1]-t) @ R
    return max(abs(p[0])-.0152, Y0-p[1], p[1]-Y1, p[2]-RIM-.003)


def success(r):
    a, b = out(r, 'right_cell'), out(r, 'left_cell')
    return dict(right_out=a > 0, left_out=b > 0, still=max(r.speed(n) for n in ('right_cell', 'left_cell', 'remote')) < .02, right_mm=1e3*a, left_mm=1e3*b)
