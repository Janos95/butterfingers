"""Source: https://www.youtube.com/watch?v=AzwvXNOOKQc | 90–100 s | Licence: CC BY

Push the small loose sprocket onto the splined hub of the rear wheel until it lies flat on the ring in front of the large sprockets.
Recording: YouTube AzwvXNOOKQc (CC BY), 90 to 100 s: one hand brings a small sprocket, turns it until its splines fit, and pushes it on. The film goes on with two more of them; here it is one, and it is in the hand at the start.

Sizes: hub of the Shimano HG kind. 34.6 mm over the nine splines (guides on the web: 34 to 34.9, a spacer for it is bored to 35 mm), sprocket with 13 teeth of 12.7 mm pitch: 56.4 mm over the teeth, 1.8 mm thick,
next sprockets 4.35 mm apart. The hub sticks out by 11 mm from the ring (film).
Guesses that matter: grooves 1.8 mm deep, eight of them 16 degrees wide and one 26; room between sprocket and hub .15 mm on every side, that is half a degree in turn to each side.
The wheel is fixed (in the film it stands between the knees); it does not turn on its axle, nor the hub in the wheel.

THE PATH IS OURS.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

GROOVE, HELD = 90., 25.                                  # where the wide groove of the hub is, and the wide spline of the sprocket at the start: degrees, counter-clockwise from the right, seen from the front


def lying(turn):
    """Rotation (x, y, z, w) of the sprocket: its back to the wheel, its wide spline at `turn`."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    return mat_quat(np.array([[c, -s, 0], [0, 0, -1], [s, c, 0]]))


scene = dict(
    title='Fit the small sprocket fully onto the black hub in the middle of the wheel so it rests flat against the ring in front of the larger sprockets. Let go.',
    task='sprocket_on_hub', exposure=1.8, floor=-.34, holding=.0560, clearance=3.,
    objects=[
        dict(name='sprocket', model='sprocket', at=[.0, -.170, .060], quat=lying(HELD), **loose('metal', .016)),
        dict(name='wheel', model=('bike_wheel', dict(turn=GROOVE)), at=[0, 0, 0]),
        dict(name='room', model=('round_table_room', dict(high=.34, half=2.2)), at=[0, -1.2, 0]),
    ],
    views=[dict(eye=(.20, -.42, .20), target=(0, -.04, .01), fov=42), dict(eye=(-.38, -.25, .10), target=(0, -.03, .0), fov=42)],
)


def success(r):
    R, p = r.frame('sprocket')                           # z of the sprocket is the axle, out of the wheel
    return dict(on_the_ring=-.0010 < -p[1] < .0008, in_the_middle=float(np.hypot(p[0], p[2])) < .0008, flat=float(-R[1, 2]) > .9995, at_rest=r.speed('sprocket') < .02,
                released=np.linalg.norm(r.points('sprocket', 'hand'), axis=1).min() > .02, stands_off_mm=float(-1e3*p[1]))
