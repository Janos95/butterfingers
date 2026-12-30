"""Source: https://hd-epic.github.io/ (dataset) | 1099–1117.5 s, 47–57 s | Licence: CC BY-NC 4.0

Clip a butterfly can opener onto the rim of a full can. HD-EPIC (CC BY-NC 4.0, NON-COMMERCIAL), P07-20240531-201703, 1099 to 1117.5 s: the person clips it on, turns, finds it does not hold, and needs three goes; also
P07-20240529-131737, 47 to 57 s. One moving camera.

The opener is in the hand from the start, open. Its cutting wheel has to come down inside the rim and its toothed wheel under the rim from outside, then the handles are squeezed. The first cut and the turning are left out.

Sizes: can 73 x 110 mm (standard 400 g can: seam 3 mm high, 1.5 mm out over the body, lid 4.6 mm down), opener 160 mm as in the film (2.2 cans), wheels 18 and 13 mm as such openers have them (from memory). Guesses: the
stiff joint (.5 N m, so that the open tool does not fall shut in the jaws), weights. STAND-INS: the lid is not cut (shut, the wheel ends .6 mm above it), the key does not turn; the can stands on the chopping board, not beside it.
"""
import numpy as np

from engine.compile import mat_quat

CAN, BOARD = np.array([.515, .030]), .020
R, H, WHEELS, CUT, FEED = .0365, .110, -.022, .0073, -.0073          # as in models/can_opener.py
OPEN = .35
TIP = OPEN/2                                             # the open opener is held level: each half leans by half the angle
START = np.array([.400, .055, .260])                     # the rivet at the start



def held(lean):
    """Rotation of the opener's upper half: handles to the robot's right, wheels at the can, upper handle lifted by `lean` (rad)."""
    c, s = np.cos(lean), np.sin(lean)
    return np.array([[0, -1., 0], [1., 0, 0], [0, 0, 1.]]) @ np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])


scene = dict(
    title='Clip the can opener onto the rim of the can and keep its handles squeezed shut: the cutting wheel inside the rim, the toothed wheel under the rim on the outside',
    task='can_opener_on_rim', exposure=1.0, holding=.0675,
    objects=[
        dict(name='opener', model='rim_opener', at=START.tolist(), quat=mat_quat(held(TIP)).tolist(), mass=.14, friction=.6, roll=.0005, joints={'lower': dict(mass=.07, friction=.5, damping=.02, stiffness=0., mu=.6, q0=OPEN)}),
        dict(name='can', model='food_can', at=[*CAN, BOARD+.0002], yaw=200., mass=.46, friction=.35, roll=.0005),
        dict(name='worktop', model='can_counter', at=[0, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.9)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.82, -.24, .40), target=(.445, .01, .15), fov=45), dict(eye=(.80, -.15, .33), target=(.47, .0, .13), fov=45)],
)


def wheels(r, i=-1):
    """Middle of the cutting wheel's edge side and of the toothed wheel in the can's frame, and the joint's angle."""
    q = float(r.states[i, r.index('opener/lower'), 13])
    c, s = np.cos(q), np.sin(q)
    low = np.array([WHEELS*c-FEED*s, .0002, WHEELS*s+FEED*c])          # turned by q about -y
    R0, t = r.frame('opener', i)
    return [r.local(R0 @ p+t, 'can', i) for p in (np.array([WHEELS, -.00275, CUT]), low)]+[q]


def success(r):
    a, b, q = wheels(r)
    ra, rb = np.hypot(*a[:2]), np.hypot(*b[:2])
    return dict(cutter_inside=bool(.0310 < ra < .0350), cutter_down=bool(a[2]-.0090 < H-.0020), feed_outside=bool(rb > .0350), feed_under=bool(H-.0065 < b[2]+.0065 < H-.0022), shut=q < .07,
                can_stands=r.tilt('can') < 4, still=max(r.speed('can', .2), r.speed('opener', .2)) < .02, angle=float(np.degrees(q)), cutter_r_mm=1e3*ra, cutter_below_mm=1e3*(H-a[2]+.0090), feed_r_mm=1e3*rb, feed_below_mm=1e3*(H-b[2]-.0065))
