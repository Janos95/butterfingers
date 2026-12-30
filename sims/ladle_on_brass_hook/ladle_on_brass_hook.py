"""Source: https://hd-epic.github.io/ (dataset) | 23–28 s | Licence: CC BY-NC 4.0

A ladle is hung by the wire eye at the end of its handle on the free one of three brass S hooks.

From HD-EPIC, P05-20240425-173353, seconds 23 to 28 (CC BY-NC 4.0). Measured in the film, the bricks of the hearth as the scale: rail 12 mm, hooks of 3.4 mm wire and 75 mm high,
18 and 22 mm apart, eye of the ladle 11 x 18 mm inside; turner and painted strip hang on the two other hooks.
Guessed: weights (ladle .125, hook .012, turner .11, strip .045 kg), friction, the depth of things behind the rail. The film does not show how the ladle hangs at the end.
Left out: a flat bar that crosses the loops of the hooks in the film. Fixed instead of hanging: the sieve and the towels beside it.
What is hard: the hook is loose on the rail and swings away; +-4 mm sideways is all there is, 6 mm fail; the arm covers hook and eye for the outside camera.
The path is ours; the ladle is in the hand at the start. Passes when the lower loop of the right hook goes through the eye and the ladle hangs from it alone, let go, with the hook on its rail and the others still hanging.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

Z = .80                                                  # the rail over the cooker's top
HOOKS = dict(hook_1=-.068, hook_2=-.050, hook=-.028)     # from left to right; the last is the free one
WIRE, LOOP, LOW, TIP = .0017, .0125, .0514, .0090        # as in models/pressure_cooker.py
WIDE, TALL = .0055, .0090                                # half the eye of the ladle
GRIP = .045                                              # the hand holds the handle so far below the middle of the eye
SEAT = -LOW-LOOP+WIRE                                    # top of the wire at the bottom of a hook's loop, under the rail


def turn(axis, deg):
    a, t = np.asarray(axis, float), np.radians(deg)/2
    return quat_mat(np.r_[a*np.sin(t), np.cos(t)])


EYE0, R0 = np.array([-.20, -.30, Z-.26]), turn([0, 0, 1], 35) @ turn([0, 1, 0], 25)       # how the ladle is held at the start

scene = dict(
    title='Hang the ladle by the wire eye at the end of its handle on the free brass hook, the right one of the three on the rail, and let go of it', task='hdepic_P05-20240425-173353_23', exposure=1.2, holding=.0124, clearance=2.,
    objects=[
        dict(name='ladle', model='ladle', at=EYE0.tolist(), quat=mat_quat(R0).tolist(), **loose('metal', .125)),
        *[dict(name=n, model='brass_hook', at=[x, 0, Z], **loose('metal', .012)) for n, x in HOOKS.items()],
        dict(name='turner', model='hanging_turner', at=[HOOKS['hook_1'], 0, Z+SEAT-.0053], **loose('metal', .11)),
        dict(name='strip', model='painted_strip', at=[HOOKS['hook_2'], 0, Z+SEAT-.0053], **loose('wood', .045)),
        dict(name='hearth', model='hearth', at=[0, 0, Z]),
        dict(name='room', model=('shell', dict(half=(1.6, 1.9), floor=-.901, high=1.56, back=.60)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.40, -.55, .95), target=(-.05, 0, .68), fov=42), dict(eye=(-.16, -.20, .80), target=(-.03, 0, .74), fov=40)],
)


def success(r):
    """The lower loop of the right hook goes through the eye, and the ladle hangs from it alone."""
    R, t = r.frame('hook')
    a = np.radians(np.arange(0, -181, -6))
    loop = np.vstack([np.stack([0*a, LOOP*np.cos(a), -LOW+LOOP*np.sin(a)], 1), [[0, -LOOP*1.05, -LOW+TIP]]]) @ R.T+t
    Q, q = r.frame('ladle')
    p = (loop-q) @ Q                                     # the wire's middle, seen from the eye
    k = np.flatnonzero(np.sign(p[1:, 1]) != np.sign(p[:-1, 1]))
    inside = [abs(x) < WIDE and abs(z) < TALL for x, z in ((p[i]+(p[i+1]-p[i])*p[i, 1]/(p[i, 1]-p[i+1, 1]))[[0, 2]] for i in k)]
    y = r.frame('hand')[1]
    return dict(through_the_eye=sum(inside) == 1, on_the_rail=abs(t[2]-Z) < .004 and abs(t[1]) < .006, hangs=r.speed('ladle') < .10, others_hang=min(r.frame(n)[1][2] for n in ('turner', 'strip'))-Z > -.080,
                released=np.linalg.norm(r.points('ladle')-y, axis=1).min() > .03, eye_mm=1e3*(q[2]-Z))
