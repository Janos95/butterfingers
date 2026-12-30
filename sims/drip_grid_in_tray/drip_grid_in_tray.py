"""Source: https://holoassist.github.io/ (dataset) | 268.6–273.6 s | Licence: CDLA-Permissive-2.0

Lay the steel grid into the recess of a coffee machine's drip tray. Recording: HoloAssist, R101-2Aug-Coffee, 268.6 to 273.6 s (CDLA-Permissive-2.0), bare hands.

In the video the person holds the tray in the left hand over the sink and lays the grid in with the right: held by one long edge, near the middle; the far long edge goes in first, then the near one drops in.
Here the tray stands on a worktop with its front flush with the edge, so that a hand has the same free air in front of and under it. The grid is in the hand at the start, as in the video.
Sizes from the pictures against the hand and the bottle beside it, +-7 %: grid 330 x 122 mm, recess 1.5 mm larger on each side. Guesses: a plain sheet 2 mm thick, the ledge 3 mm below the tray's top, weights, friction, depth of the pan.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

HOUSE, AT, GRID, THICK, SUNK, PLAY = (.392, .182, .058), (.028, .018), (.330, .122), .002, .003, .0015        # as in models/tray_table.py
TRAY = np.array([-.196, .003, .0001])
SEAT = TRAY+[AT[0]+PLAY, AT[1]+PLAY, HOUSE[2]-SUNK]       # where the grid's corner ends
GRIP = np.array([.165, .0000, THICK/2])                    # the hand's origin in the grid's frame; the tips reach 9 mm further


def turn(rx=0., ry=0., rz=0.):
    """The grid's rotation: lifted at its near edge by rx degrees (the far one goes down), rolled by ry, turned by rz."""
    a, b, c = np.radians([-rx, ry, rz])
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Z @ X @ Y


def hand(R):
    """The hand's rotation when it holds the grid so: jaws across the sheet, fingers along the grid's y."""
    return np.column_stack([R[:, 2], -R[:, 0], -R[:, 1]])


R0 = turn(20., 0., 8.)
START = SEAT+[.05, -.05, .16]

scene = dict(
    title='Lay the steel grid flat in the recess of the grey drip tray, flush all around with the raised ring facing up, and let go.', task='drip_grid_in_tray', exposure=.4, holding=.002, clearance=1.5,
    objects=[
        dict(name='grid', model='drip_grid', at=START.tolist(), quat=mat_quat(R0).tolist(), **loose('metal', .37)),
        dict(name='tray', model='drip_tray', at=TRAY.tolist(), **loose('metal', 1.3)),
        dict(name='counter', model='white_counter', at=[0, .475, 0]),
        dict(name='room', model='grey_room', at=[0, .3, 0]),
    ],
    views=[dict(eye=(.45, -.45, .60), target=(0, .08, .05), fov=50), dict(eye=(-.35, .45, .45), target=(0, .06, .05), fov=50)],
)


def success(r):
    p = r.points('grid', 'tray')
    z = p[:, 2]-(HOUSE[2]-SUNK)                           # 0 is on the ledge, 3 on the tray's top beside the recess; the ring round the cup stand is .8 higher than the sheet
    low, high = z.min(), np.array([z[(np.sign(p[:, 0]-HOUSE[0]/2) == s) & (np.sign(p[:, 1]-AT[1]-GRID[1]/2) == t)].min(initial=1.) for s in (-1, 1) for t in (-1, 1)]).max()
    return dict(flat_in_the_recess=low > -.0015 and high < .0010, right_side_up=z.max() > THICK+.0003, tray_stands=r.tilt('tray') < 2, still=r.speed('grid') < .03,
                released=np.linalg.norm(r.points('grid', 'hand'), axis=1).min() > .03, low_mm=1e3*low, high_mm=1e3*high)
