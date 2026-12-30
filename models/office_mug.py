"""(DROID REAL lab office desk 4dbb5646).

All loose desk objects have z = 0 at their resting bottom, and gripped rim surfaces have dense 4.5 mm
mesh rings so gripper jaws register contacts cleanly without sinking in.
"""
import numpy as np

from models import kit as K
from models.kit import model


@model
def office_mug_desk(size=(.80, 1.60), ground=-.68):
    """Bright white rectangular office desk in REAL lab (4dbb5646); z = 0 is top surface."""
    white = K.material('office_mug_odesk_white', (.88, .88, .87), .25)
    leg = K.material('office_mug_odesk_leg', (.18, .18, .19), .50)
    outlet = K.material('office_mug_odesk_outlet', (.58, .59, .60), .35, .60)
    lx, ly = size[0] / 2., size[1] / 2.
    parts = [
        K.box('top', (-lx, -ly, -.028), (lx, ly, 0.), white, .003, 1),
        K.box('grommet', (.08, -.06, -.001), (.20, .06, .0002), outlet),
    ]
    for i, (x, y) in enumerate(((-lx + .06, -ly + .08), (lx - .06, -ly + .08), (-lx + .06, ly - .08), (lx - .06, ly - .08))):
        parts.append(K.box(f'leg_{i}', (x - .025, y - .025, ground), (x + .025, y + .025, -.028), leg))
    return parts


@model
def office_mug_black(r=.044, height=.102, wall=.0072):
    """Black ceramic mug (~8.8 cm dia x 10.2 cm tall) with white interior and dense 4.5 mm rim points."""
    black = K.material('office_mug_bmug_black', (.06, .06, .065), .28)
    white = K.material('office_mug_bmug_white', (.86, .86, .85), .24)
    q = r - wall
    zs_out = list(np.linspace(.062, height - .003, 9))
    zs_in = list(np.linspace(height - .003, .062, 9))
    prof = (
        [(0, 0), (r - .006, 0), (r, .010)]
        + [(r, z) for z in zs_out]
        + [(r - .001, height), (q + .001, height)]
        + [(q, z) for z in zs_in]
        + [(q, .008), (0, .008)]
    )
    mug = K.revolve('mug', prof, black, 72)
    K.paint(mug, white, lambda c, n: (c.x * n.x + c.y * n.y < -.01 or n.z > .6) and c.z > .006)
    path = K.smooth([(0, -r + .002, .080), (0, -r - .024, .078), (0, -r - .029, .052), (0, -r - .022, .026), (0, -r + .002, .022)], 5)
    mug = K.join(mug, K.sweep('handle', path, K.circle(.0055, 10), black, (1, 0, 0)))
    mug.name = 'mug'
    return [mug]


@model
def wooden_orange_marker(r=.0075, length=.138):
    """Wooden-body marker with bright orange-red cap lying flat along +x (z = 0 resting bottom)."""
    tan = K.material('office_mug_marker_tan', (.72, .56, .34), .55)
    orange = K.material('office_mug_marker_orange', (.82, .18, .08), .32)
    ob = K.revolve('marker', [(0, 0), (r, 0), (r, length * .72), (r * 1.06, length * .72), (r * 1.06, length), (0, length)], tan, 24)
    K.paint(ob, orange, lambda c, n: c.z > length * .70)
    return [K.move(ob, (-length / 2., 0., r * 1.06), (0, 90, 0))]
