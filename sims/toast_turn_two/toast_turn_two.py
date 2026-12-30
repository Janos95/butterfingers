"""Source: https://huggingface.co/datasets/x-square-robot/XRZero-G1-Data-Preview-100h (dataset) | 19–33 s | Licence: Apache-2.0

Turn over the two left slices of toast in the steel tray with the green turner.

Recording: XRZero-G1-Data-Preview-100h (x-square-robot, Apache-2.0), bimanual, episode 2497, 19 to 33 s: a gripper with a green nylon turner in its jaws turns over a slice of toast in a deep tray; the turned slice
lands on its neighbour and has to be pushed back. The turner is in the jaws from the start, as there.

What makes it hard: the blade (1 mm at its edge) must lie flat on the bottom to go under a slice, and from above the blade hides the slice's edge; the slice must be carried away from its neighbour before it is
turned (gaps between the slices 12 to 20 mm, slice 100 wide), or it comes down on it and does not lie flat; the handle must clear the rim of the tray, 43 mm above the bottom.

Measured in the film (toast 10 cm long taken as the scale): slices 106 to 92 x 100 x 14.5 mm, tray 374 x 274 over its rim and 46 deep, blade 92 x 86, handle rising by 33 degrees. The places of the slices are those of
the film. It looks like polished steel; one side view could also be glass. Guesses: all weights, friction, the counter, the room.
Checked: doing nothing 0, random moves up to 2 cm and 15 degrees beside the path 0 of 32, the path 2.5 cm aside 0 of 8, 1 and 2 mm aside 14 of 16, 3 and 5 mm 12 of 16; with 12 rests of 10 s it passes; no contact lost.
STAND-IN: the slices are stiff (real toast bends by some mm). Bottom of the tray 3 mm and not .7. The path is ours, not the recorded one; the film turns one slice, here it is two.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

BLADE, GRIP, RISE, FLOOR, THICK = .092, .178, np.radians(33.), .0030, .0145       # as in models/toast_and_tools.py; GRIP: where the jaws hold the handle, from its foot
SPOTS = dict(toast_far_left=(.004, .060, -10.), toast_near_left=(-.030, -.059, 0.), toast_far_right=(.111, .058, -9.), toast_near_right=(.080, -.053, 11.))       # x, y, yaw
START = [-.120, .0, .085, 8.]                            # the turner's tip at the start: x, y, z, how far its nose points down (degrees)


def turner(x, y, z, down=0., roll=0., yaw=0.):
    """Pose (4x4) of the turner, whose tip is its origin and whose blade reaches back along -x; roll: about the middle line of the blade."""
    d, r, w = np.radians([down, roll, yaw])
    Y = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])
    D = np.array([[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]])
    R = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = Y @ D @ R, (x, y, z)
    return m


HAND = np.eye(4)                                         # the hand, seen from the turner: the fingers point down along the handle, the jaws close across it
back = np.array([-np.cos(RISE), 0, np.sin(RISE)])
HAND[:3, 2], HAND[:3, 0] = back, (0, -1, 0)
HAND[:3, 1] = np.cross(HAND[:3, 2], HAND[:3, 0])
HAND[:3, 3] = [-BLADE+.008-GRIP*np.cos(RISE), 0, .0032+GRIP*np.sin(RISE)]
first = turner(*START)

scene = dict(
    title='With the green turner turn over the two slices of toast next to the empty end of the steel tray, so that their brown sides are up. In the end all four slices lie flat on the bottom of the tray', task='toast_turn_two',
    exposure=.4, holding=.0125, start_over='path first',
    objects=[
        dict(name='turner', model='green_turner', at=first[:3, 3].tolist(), quat=mat_quat(first[:3, :3]).tolist(), **loose('plastic', .075)),
        *[dict(name=n, model=('white_toast', dict(seed=i)), at=[x, y, FLOOR+.0002], yaw=w, **loose('food', .032)) for i, (n, (x, y, w)) in enumerate(SPOTS.items())],
        dict(name='tray', model='steel_tray', at=[0, 0, .0002], **loose('metal', .62)),
        dict(name='counter', model='toast_counter', at=[.05, .10, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.4, y0=-2.4, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.80]),
    ],
    views=[dict(eye=(.45, .55, .60), target=(.0, .0, .03), fov=45)],
)


def success(r):
    out, low = {}, {}
    for n in SPOTS:
        p = r.points(n, 'tray')
        low[n] = p[:, 2].max()-FLOOR
        out[n] = p[:, 2].max() < FLOOR+THICK+.003 and p[:, 2].min() > FLOOR-.002 and np.abs(p[:, 0]).max() < .18 and np.abs(p[:, 1]).max() < .12
    turned = {n: r.tilt(n) for n in SPOTS}
    return dict(far_left_turned=turned['toast_far_left'] > 170, near_left_turned=turned['toast_near_left'] > 170, right_ones_not_turned=max(turned['toast_far_right'], turned['toast_near_right']) < 10,
                all_flat_in_tray=all(out.values()), still=max(r.speed(n) for n in SPOTS) < .03, far_left_deg=turned['toast_far_left'], near_left_deg=turned['toast_near_left'], highest_mm=1e3*max(low.values()))
