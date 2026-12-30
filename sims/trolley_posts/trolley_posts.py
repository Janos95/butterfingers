"""Source: https://holoassist.github.io/ (dataset) | 24–260 s | Licence: CDLA-Permissive-2.0

Put the two double posts of a small trolley onto the two loose halves of its base. built for hardness; not measured finely.

Film: HoloAssist z099-july-13-22-rashult_assemble (Microsoft, CDLA-Permissive-2.0), 24 to 260 s: somebody puts the bent black tubes of a small trolley together: base halves, double posts of a lower and an upper piece, posts onto the pegs of the base.
In the film the first post is put on the wrong way round, taken off, turned by 180 degrees and put on again (218 to 242 s), the second one is turned too. From 400 s on the trays are bolted to the plates, between the posts: so all plates belong on the inner side.
By eye, with the base taken for 38 x 28 cm: tubes 22 mm, 54 mm from middle to middle, a piece 32 cm. A base is NOT a closed ring: it is two halves, that only the posts hold together.
THE PATH IS OURS, with the Franka (71 s). Hidden: a piece turned by 180 degrees goes on just as far and stands as well, only its plate is then outside. Changed: a post is put together in its place on the base, not in the hands before; the two tubes of each half are together already; the screws (film: 43 to 85 s and later) are left out, a post stands by its plugs.
Guesses: plugs 19.0 mm in sockets of 19.6 mm (.3 mm of room all round), 33 mm deep; weights from steel tube with walls of .8 mm. Stand-ins: the tubes are straight, in the film they come a little closer at the plate; a plug is a step, not a drawn-in tube.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

HALF, SHOULDER, END, LONG = .027, .050, .190, .320       # as TROLLEY in models/shaver_and_clock.py
C, RING = np.array([.520, 0.]), -3.                      # the middle of the base, how it is turned
NEAR, NYAW = (-.036, .002), 2.                           # the near half stands away from the far one, a little askew


def turn(axis, deg):
    a = np.radians(deg)/2
    return quat_mat(np.r_[np.asarray(axis, float)*np.sin(a), np.cos(a)])


X, Z = (1, 0, 0), (0, 0, 1)
# how a piece lies: the way its upper end points (+1: +y), whether its plate is on top, where its middle is, how it is turned
LIE = dict(low_1=(1, True, (.330, .425), 4.), up_1=(-1, False, (.445, .420), -5.), low_2=(1, False, (.335, -.420), -6.), up_2=(1, False, (.450, -.430), 3.))


def lying(name):
    """Rotation and place of a piece at the start."""
    end, top, at, yaw = LIE[name]
    R = turn(Z, yaw) @ turn(X, -90*end) @ turn(Z, 180 if (end > 0) == top else 0)
    return R, np.array([*at, .0111])-R @ [0, 0, LONG/2]


def piece(name, model):
    R, p = lying(name)
    return dict(name=name, model=model, at=p.tolist(), quat=mat_quat(R).tolist(), **loose('metal', .29))


scene = dict(
    title='Two loose halves of a small black trolley base lie on the desk, their four short pegs pointing up. Put the four double tubes on them, so that a double post stands on each short side of the base: the two lower pieces (plate with a hole near the lower end, pegs on top) each '
          'go down over two pegs, one of each half, and the two upper pieces (plate with a hole near the upper end) on top of them. Every joint is pushed together until there is no gap, and all four plates are on the inner side of the tubes, the side that faces the other post. Then let go',
    task='trolley_posts', exposure=.6, clearance=0.,
    objects=[
        piece('low_1', 'lower_trolley_post'), piece('up_1', 'upper_trolley_post'), piece('low_2', 'lower_trolley_post'), piece('up_2', 'upper_trolley_post'),
        dict(name='half_1', model='trolley_base_half', at=[*C.tolist(), .0002], yaw=RING, **loose('metal', .27)),
        dict(name='half_2', model='trolley_base_half', at=[C[0]+NEAR[0], C[1]+NEAR[1], .0002], yaw=RING+180+NYAW, **loose('metal', .27)),
        dict(name='desk', model='shaver_desk', at=[.12, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-1.8, x1=2.2, y0=-2.2, y1=2.0, floor='planks', back='white', left='white')), at=[0, 0, -.74]),
    ],
    views=[dict(eye=(1.55, -.75, .85), target=(.48, 0, .20), fov=42), dict(eye=(.52, -1.25, .60), target=(.48, 0, .22), fov=50)],
)


def success(r):
    P = {n: r.frame(n) for n in ('half_1', 'half_2', 'low_1', 'low_2', 'up_1', 'up_2')}
    at = lambda n, p: P[n][0] @ np.asarray(p, float)+P[n][1]
    apart = lambda a, b: min(max(np.linalg.norm(a[0]-b[i]), np.linalg.norm(a[1]-b[1-i])) for i in (0, 1))     # two ends on two ends, either way
    rim = lambda n: [at(n, (s*HALF, 0, 0)) for s in (-1, 1)]
    top = lambda n: [at(n, (s*HALF, 0, LONG)) for s in (-1, 1)]
    pegs = [[at('half_1', (HALF, e*END, SHOULDER)), at('half_2', (HALF, -e*END, SHOULDER))] for e in (-1, 1)]
    mid = [np.mean(p, 0) for p in pegs]
    best = None
    for l in (('low_1', 'low_2'), ('low_2', 'low_1')):
        for u in (('up_1', 'up_2'), ('up_2', 'up_1')):
            low = max(apart(rim(l[i]), pegs[i]) for i in (0, 1))
            up = max(apart(rim(u[i]), top(l[i])) for i in (0, 1))
            if best is None or low+up < best[0]+best[1]:
                best = low, up, l, u
    low, up, l, u = best
    inner = [(mid[1-i]-mid[i])/np.linalg.norm(mid[1-i]-mid[i]) for i in (0, 1)]
    face = {n: float(P[n][0][:, 1] @ inner[i]) for i in (0, 1) for n in (l[i], u[i])}
    return dict(lower_on=low < .0020, upper_on=up < .0020, plates_inside=min(face.values()) > .98, upright=max(r.tilt(n) for n in ('low_1', 'low_2', 'up_1', 'up_2')) < 3,
                still=max(r.speed(n) for n in ('low_1', 'low_2', 'up_1', 'up_2')) < .03, let_go=min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in ('low_1', 'low_2', 'up_1', 'up_2')) > .01,
                low_mm=1e3*low, up_mm=1e3*up, wrong_side=sum(v < 0 for v in face.values()))
