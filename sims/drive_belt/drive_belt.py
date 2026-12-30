"""Source: https://holoassist.github.io/ (dataset) | 83–118 s | Licence: CDLA-Permissive-2.0

a chain. A loose drive belt is laid into the grooves of three wheels and tightened with a lever that presses a small fourth wheel onto it.

From HoloAssist, R200-7Nov-Belt, 83 to 118 s (CDLA-Permissive-2.0), a training cabinet for electricians. Seen there: at first the belt hangs behind the wheels, between them and the wall, and looks right from the front (56 to 77 s, marked
"wrong: aligns the belt inside the wheels instead of around them"); it is taken into the groove of the left wheel (89 to 93 s), of the right one (93 to 103 s), pulled below the lower one (103 to 107 s), and the red lever is pulled to the
front (109 to 116 s), which presses the small wheel down onto the upper run. The person does it with two hands, our path with one.
Sizes from the hands in the picture, +-15 %: wheels 150, 150 and 90 mm, 440 mm between the upper two; small wheel 60 mm, it goes down by 115 mm; belt 1.49 m round, 13 x 8 mm.
Guessed: groove (18 mm wide at its mouth, flanks 16 to 18 degrees each, 14 mm deep), flange behind each wheel on which the belt hangs, belt (E 150 MPa in tension, 6 kN; bends 1000 times more easily than solid rubber, .0006 N m2), weight 1150 kg/m3,
friction .5, bearings.
STAND-INS: the belt is a flat band with a thick round skin instead of a wedge; it hangs between the flanks of the groove as a V belt does and does not reach the bottom. The clamp is a lever and a slide with a fixed ratio (68 mm per
radian) and a catch of 36 N at the end; a real toggle gets stiffer and then goes over its dead point. Tight, the belt pulls with about 30 N, a real one with 50 to 150 N (estimate). More is not possible with this catch: it resists the hand
on the way in as much as it holds afterwards, so at the middle of the red grip the arm needs 58 N already, of the 60 it has; 50 N in the belt would need about 85. A catch that only holds against going back would do it (62 to 65 N at the
small wheel instead of 120). The wheels turn freely, the small one does not turn.
What is hard: (d) the belt hangs behind the wheels and looks nearly right; one that is missed at the lower wheel shows only after the lever is down, or never: the lever goes down all the same; (a) the belt pushes back against the lever.
The path is ours, 32 s.
"""
from pathlib import Path

import numpy as np

from engine.materials import catch
from engine.strands import strip

WHEELS = dict(left=(-.22, .46, .075, .012), right=(.22, .46, .075, .012), lower=(0., .24, .045, .011))      # x, z, rim radius, groove depth (models/pressure_cooker.py)
LONG, WIDE, THICK, YOUNG, N, LANES = 1.4885, .005, .008, 150e6, 112, 1                                        # the skin adds half the thickness all round: 13 x 8 mm
SAG = .035                                               # how far the upper run hangs through between the two wheels
file = Path(__file__).with_suffix('.npz')


def hung():
    """Around the flanges behind the left and right wheel, the rest hanging down in an arc: from there it settles."""
    q, y = .052+.0045, .029
    a = np.linspace(np.pi, np.pi/2, 40)
    L = np.c_[-.22+q*np.cos(a), .46+q*np.sin(a)]
    R = np.c_[-L[::-1, 0], L[::-1, 1]]
    top = np.linspace(L[-1], R[0], 60)[1:-1]; top[:, 1] -= SAG*(1-(top[:, 0]/top[-1, 0])**2)
    half = np.vstack([L, top, R])
    need = LONG-np.linalg.norm(np.diff(half, axis=0), axis=1).sum()
    lo, hi = .01, .6
    for _ in range(50):                                  # an ellipse below, as deep as the rest of the length asks for
        b = (lo+hi)/2; t = np.linspace(0, np.pi, 400); e = np.c_[(.22+q)*np.cos(t), .46-b*np.sin(t)]
        lo, hi = (b, hi) if np.linalg.norm(np.diff(e, axis=0), axis=1).sum() < need else (lo, b)
    p = np.vstack([half, e[1:-1]]); p = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.arange(N)*s[-1]/N
    return np.c_[np.interp(u, s, p[:, 0]), np.full(N, y), np.interp(u, s, p[:, 1])]


belt = strip('belt', hung(), [0, 1, 0], LONG, WIDE, THICK, YOUNG, 1150., .5, slow=.004, closed=True, lanes=LANES, colour=(.035, .035, .04))
belt['strip']['bend'] = (.12, .12)                       # N m: a V belt bends far more easily than solid rubber of that tension modulus; .0006 N m2 for the whole belt
if file.exists() and 'belt' in np.load(file):
    belt['start'] = np.load(file)['belt'].astype(float)
scene = dict(
    title='Put the loose belt on the drive: it lies in the grooves of the left, the right and the lower black wheel and runs under the small middle wheel, and the red lever is pulled forward and stays there, so that the belt is tight',
    task='holo_r200_87_116', exposure=2.6, physics=dict(substeps=5, searches=5),
    objects=[
        dict(name='drive', model='belt_drive', at=[0, 0, 0], joints=dict(
            **{n: dict(mass=m, friction=.03, damping=.002, mu=.5) for n, m in (('left', 1.2), ('right', 1.2), ('lower', .5))},
            press=dict(mass=.35, friction=3., damping=4., mu=.35, stiffness=5., rest=-.75, **catch(36., at=.115, near=.005), gear=dict(source='drive/lever', ratio=.115/1.70)),
            lever=dict(mass=.12, friction=.3, damping=.02, mu=.6))),
        dict(name='room', model='printer_room', at=[0, .4, 0]),
    ],
    sheets=[belt],
    views=[dict(eye=(.30, -1.05, .62), target=(0, 0, .47), fov=46), dict(eye=(-.05, -.42, .70), target=(-.17, 0, .47), fov=50)],
)


def success(r):
    p = r.sheet('belt').p.reshape(N, LANES+1, 3).mean(1)
    out, seen = {}, {}
    down = r.frame('drive/press')[1][2]
    for n, (x, z, rim, deep), way in [(n, WHEELS[n], way) for n, way in (('left', (-.95, .3)), ('right', (.95, .3)), ('lower', (0, -1)))]+[('press', (0., down, .030, .008), (0, -1))]:
        d = p-[x, 0, z]
        q = np.hypot(d[:, 0], d[:, 2])
        k = (d[:, [0, 2]] @ np.array(way)/q > .8) & (q < rim+.05)          # the part of the belt on the far side of this wheel
        out[f'in_{n}'] = bool(k.sum() >= 2 and (q[k] < rim).all() and (abs(p[k, 1]) < .0060).all())
        seen[f'{n}_out_mm'], seen[f'{n}_aside_mm'] = (1e3*(q[k].max()-rim), 1e3*abs(p[k, 1]).max()) if k.any() else (99., 99.)
    R = r.frame('drive/lever')[0]
    turn = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    t = [r.frame(h)[1] for h in ('hand', 'hand2') if h in r.e.names]
    near = np.vstack([p, r.points('drive/lever')])
    pull = YOUNG*WIDE*THICK*(np.linalg.norm(p-np.roll(p, -1, 0), axis=1).sum()/LONG-1)
    out.update(tight=pull > 10, lever=turn > 93.5, let_go=min(np.linalg.norm(near-u, axis=1).min() for u in t) > .025, still=float(np.linalg.norm(r.sheet('belt').x[-1]-r.sheet('belt').x[-20:][0], axis=1).max()) < .002)
    return dict(out, lever_deg=turn, pull_N=float(pull), **seen)
