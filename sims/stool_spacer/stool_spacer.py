"""Source: https://holoassist.github.io/ (dataset) | 156.5–163.5 s | Licence: CDLA-Permissive-2.0

Stand the white spacer with its screw on a bar of the upturned stool, the screw in one of the four holes. HoloAssist z082-july-06-22-marius_assemble, 156.5 to 163.5 s (CDLA-Permissive-2.0).

The stool lies on its seat, legs up. The spacer is a small cup with a hole in its bottom and a saddle below that fits the bar; the screw stands in it
loosely, head in the cup, and sticks out below. It must meet a hole of 5 mm that the spacer hides while the hand comes down; if it does not, the screw is pushed up and stands high in the cup.

Measured in single pictures with the seat as the scale (320 mm, maker's number; .87 mm a pixel, +-5 %): bar 19 wide, holes 5 (+-.7) at 114 from the middle, spacer 19 across, 17 high at the horns of its saddle, cup 13
wide, screw 22 long, head 8.3, shaft 3.8 (+-.4). So the screw has .6 mm on every side in the hole. Guesses: height of the bar (18), depth of the cup, how the bars look inside, weights, friction.
Differs from the film: the screw's thread is smooth; the other spacers, screws and the wrench on the table are left out, they lie 20 cm away; start of the hand (in the film the hands put the screw in just before).
THE PATH IS OURS: the film shows bare hands.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS

TOP, HOLE_AT, DEEP, FLOOR = .040, .114, .0115, .0040     # top of the bars, holes from the middle, how far the spacer's zero is below the hand's middle, cup's bottom above it
STOOL, YAW = (.060, .0), 4.
try:
    hand = np.load(SIMS/'stool_spacer/stool_spacer.npz')['initial_hand'].astype(float)
except FileNotFoundError:
    hand = np.r_[-.20, -.16, .25, 0, 0, 0, 1]
R = quat_mat(hand[3:7])
B = np.column_stack([R[:, 1], -R[:, 0], R[:, 2]])        # the saddle runs across the jaws' way
low = hand[:3]-DEEP*R[:, 2]

scene = dict(
    title='Put the white spacer with its screw onto one of the bars of the upturned stool, so that the screw goes into a small hole in the bar and the spacer sits flat on the bar, and let go of it',
    task='stool_spacer', exposure=.8, holding=.019, clearance=.6,
    objects=[
        dict(name='spacer', model='stool_spacer', at=low.tolist(), quat=mat_quat(B).tolist(), **loose('plastic', .0035)),
        dict(name='screw', model='stool_screw', at=(low+(FLOOR+.0001)*R[:, 2]).tolist(), quat=mat_quat(B).tolist(), **loose('metal', .0022)),
        dict(name='stool', model='stool_stool', at=[*STOOL, .0001], yaw=YAW, **loose('lacquer', 2.2)),
        dict(name='table', model=('stool_plain_table', dict(size=(1.5, 1.0))), at=[0, .10, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.38, -.42, .38), target=(-.03, -.01, .05), fov=45), dict(eye=(-.30, .28, .30), target=(-.04, .0, .04), fov=40)],
)


def success(r):
    a, b = r.local(r.track('spacer')[-1], 'stool'), r.local(r.track('screw')[-1], 'stool')
    k = int(np.round(np.arctan2(a[1], a[0])/(np.pi/2)))  # which of the four holes: all are alike
    c, s = np.cos(k*np.pi/2), np.sin(k*np.pi/2)
    x, y = c*a[0]+s*a[1]-HOLE_AT, -s*a[0]+c*a[1]
    u, v = c*b[0]+s*b[1]-HOLE_AT, -s*b[0]+c*b[1]
    # In the hole the screw stands within .6 mm of its middle and the spacer (hole 5) within 1.2 mm; the head lies on the cup's bottom. A screw beside the hole stands 13 mm higher.
    return dict(over_a_hole=bool(np.hypot(x, y) < .003), on_the_bar=bool(abs(a[2]-TOP) < .0015 and r.tilt('spacer') < 6), screw_in_the_hole=bool(np.hypot(u, v) < .002 and b[2]-TOP < FLOOR+.002),
                still=r.speed('spacer') < .03, released=np.linalg.norm(r.points('spacer', 'hand'), axis=1).min() > .01, off_mm=1e3*np.hypot(x, y), high_mm=1e3*(a[2]-TOP), screw_mm=1e3*(b[2]-TOP))
