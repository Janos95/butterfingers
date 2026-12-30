"""Source: https://hd-epic.github.io/ (dataset) | 196–203 s | Licence: CC BY-NC 4.0

The inner colander of a two-part washing bowl is clicked into its outer bowl.

From HD-EPIC, P03-20240217-091657, seconds 196 to 203; taken apart in the same film at 183 s, put together again in P03-20240217-192543 at 88 s (CC BY-NC 4.0). Seen there: white bowl whose rim is widened to a grip on
two sides; in each grip a slot cut around three sides of a tongue; cream-coloured colander with two ears that click into the slots, so that it can be tipped in the bowl; the bowl stands loose on the worktop.
Measured with the bowl's width (taken as 242 mm) as the scale: slot 28 x 9 mm, grips 25 mm wide, gap between colander and bowl 3 to 4 mm.
Guessed: the bowl's real width, height (105 mm) and weights (.21 and .12 kg); the shape of the hooks under the ears, which the film never shows (legs 1.8 mm thick and 25 mm wide in a gap of 3 x 28 mm, the hook .7 mm behind
the tongue, about 10 N to press one ear in); friction; how the ears point at the start.
What is hard: both ears must meet their slots at once, and the ears cover them; not clicked in, the colander lies only 4 to 7 mm higher; the bowl slides when it is pushed. The bowl centres the colander by itself: only the turn has to be right (6 degrees fail).
STAND-INS: a tongue moves sideways on a spring instead of bending; the slits and holes of the colander are painted, not cut.
The path is ours. Passes when both hooks stand below their tongues in the two slots, whichever ear in whichever slot, the bowl on its foot, the hand away.
"""
import numpy as np

from engine.materials import loose

TOP, DEEP = .105, .091                                   # as in models/pressure_cooker.py
BOWL, TURN = (0., 0.), 105.                              # the bowl's place; its two slots lie in this direction
SIEVE, EARS = (.285, .060), 48.                          # the colander stands there, its ears in this direction
EAR = .1216                                              # the hooked leg of an ear, from the axis
SPRING = dict(mass=.004, friction=0., damping=3., stiffness=9000., rest=0., mu=.3)     # a tongue gives way by .7 mm under 6 N: about 10 N on an ear press it in

scene = dict(
    title='Put the cream-coloured colander into the white bowl so that its two ears click into the two slots of the bowl\'s rim, both all the way down, and let go of it', task='hdepic_P03-20240217-091657_196', exposure=1.5, clearance=1.,
    objects=[
        dict(name='bowl', model='colander_bowl', at=[*BOWL, .0001], yaw=TURN, joints=dict(left=SPRING, right=SPRING), **loose('plastic', .21)),
        dict(name='colander', model='cream_colander', at=[*SIEVE, DEEP+.0001], yaw=EARS, **loose('plastic', .12)),
        dict(name='counter', model='oak_counter', at=[0, 0, 0]),
        dict(name='room', model=('shell', dict(half=(2.0, 2.0), floor=-.90, high=1.5, back=.60, rgb=(.80, .77, .76))), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.32, -.48, .46), target=(.07, .02, .06), fov=50), dict(eye=(.02, -.30, .30), target=(.0, .0, .09), fov=50)],
)


def success(r):
    """Both hooked legs stand in the slots of the bowl, below their tongues."""
    R, t = r.frame('bowl')
    Q, q = r.frame('colander')
    legs = (np.array([[-EAR, 0, 0], [EAR, 0, 0]]) @ Q.T+q-t) @ R
    legs = legs[np.argsort(legs[:, 0])]
    high = legs[:, 2]-TOP
    side = np.abs(legs[:, :2]-[[-EAR, 0], [EAR, 0]])
    y = r.frame('hand')[1]
    return dict(over_the_slots=side[:, 0].max() < .0016 and side[:, 1].max() < .0025, first_ear_down=abs(high[0]) < .0012, second_ear_down=abs(high[1]) < .0012, bowl_stands=r.tilt('bowl') < 2, still=r.speed('colander') < .02,
                released=np.linalg.norm(r.points('colander')-y, axis=1).min() > .02, high_mm=1e3*high.max(), side_mm=1e3*side.max())
