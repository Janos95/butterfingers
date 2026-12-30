"""Source: https://www.youtube.com/watch?v=hHGxJd3c1kA | 33–42.5 s | Licence: CC BY

Two forks hooked together are balanced by the end of their toothpick on the tip of a toothpick that stands in a bottle cap. Arvind Gupta, "Floating Forks" (YouTube hHGxJd3c1kA), 33 to 42.5 s, CC BY.

Only 1 mm of the standing tip carries, and the forks' toothpick is 2.2 mm thick and round: let go about 1 mm beside the tip and the forks slide off sideways, let go short of the end and they fall. Along the toothpick
there is room, 1 to 15 mm from its end. The middle of mass lies 53 mm below the tip, so that the forks hang still once they are on it. The hand and the toothpick itself hide the tip in the wrist picture.
Measured in the last picture (scale: a toothpick stands 53 mm out of the cap, forks 194 mm): how steep the forks and their toothpick hang, where the forks cross, bottle 57 x 57 x 155 mm, cap 30 mm.
Guesses: the angle between the two forks (76 degrees, from the title picture), thickness of the steel (2.2 mm, so 92 g together), bottle with sand 170 g, frictions of the table.
The film's forks come into the picture held by a hand, so they start in the jaws; the toothpick is held 3 cm from its free end. The path is ours.
Stand-ins: forks and toothpick are one body (wedged in the film), the standing toothpick is one body with the bottle; the sand does not flow.
"""
import numpy as np

from engine.materials import loose

PIN = .208                                               # height of the standing tip over the bottle's foot, as in models/coffee_and_tools.py
DOWN = np.radians(11.)                                 # their toothpick hangs 11 degrees down from its free end
START, TURN = (.16, -.10, .30), 200.
scene = dict(
    title='Balance the two hooked-together forks: lay the free end of their toothpick on the tip of the toothpick that stands in the bottle cap and let go, so that the forks hang freely from it and stay there. Then draw the hand back', task='forks_on_toothpick', exposure=1.4, holding=.0022,
    objects=[
        dict(name='forks', model='fork_pair', at=[*START], yaw=TURN, **loose('metal', .092)),
        dict(name='bottle', model='pin_bottle', at=[0, 0, .0003], yaw=20, **loose('plastic', .17)),
        dict(name='table', model='violet_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.12, -.42, .34), target=(.02, 0, .19), fov=50)],
)


def success(r):
    # the standing tip seen from the forks: how far along their toothpick from its free end, how far beside it, how far below its underside
    x, y, z = r.local(r.frame('bottle')[0] @ [0, 0, PIN]+r.frame('bottle')[1], 'forks')
    along, below = x*np.cos(DOWN)-z*np.sin(DOWN), -(x*np.sin(DOWN)+z*np.cos(DOWN))
    p = r.points('forks', 'bottle')
    side = np.abs(p[:, :2]).max(1)-.0285                 # from the bottle's walls
    cap = np.hypot(p[:, 0], p[:, 1])-.015
    clear = min(side[p[:, 2] < .114].min(initial=1), cap[(p[:, 2] > .110) & (p[:, 2] < .157)].min(initial=1))
    a, b = r.track('bottle')[0], r.track('bottle')[-1]
    return dict(on_the_tip=-.001 < along < .045 and abs(y) < .0025 and abs(below) < .0015, hangs_free=clear > .001 and r.points('forks')[:, 2].min() > .03 and r.tilt('forks') < 40, bottle_stands=r.tilt('bottle') < 3 and np.linalg.norm(a-b) < .05,
                still=r.speed('forks', last=.5) < .05, released=np.linalg.norm(r.points('forks')-r.frame('hand')[1], axis=1).min() > .03, along_mm=1e3*along, across_mm=1e3*y, below_mm=1e3*below, tilt=r.tilt('forks'))
