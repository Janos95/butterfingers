"""Source: https://archive.org/details/OverhaulingCamshaftAssemblyCrankcaseSection | 8:43–10:20 | Licence: PUBLIC DOMAIN

Crankshaft into its bearings: two bearing halves tipped over and laid in by their oil holes, shaft in, other half of the crankcase over four studs.

Recording: "Overhauling Camshaft Assembly & Crankcase Section", training film of the US Office of Education, 1945 (archive.org OverhaulingCamshaftAssemblyCrankcaseSection, Public Domain Mark 1.0), 8:43 to 10:20:
bearing halves are lifted, turned and fitted into the half-round seats of the crankcase, the crankshaft lies on the bench beside it, the other half of the case is lowered over the long studs.

What makes it hard: both halves lie as arches with the open side down and have to be tipped over before they can go in; the case stands loose on the bench and slides at every push (a finger that opens too wide between its walls moves it by 5 mm);
the shaft has to be held by its throw, 17 mm beside its axis and away from its balance: held in the middle of the pin it swings nose down by 20 to 45 degrees and does not go in. Six parts of work one after the other.
On top a trap: the oil hole is 4 mm off the middle of a bearing, one half has to be turned end for end. The wrong way round it lies just as well and everything closes over it; the hole of the seat is then covered by metal instead of open.
Play: half in its seat .35 mm all round, shaft in the bearing .4 mm, holes over the studs .7 mm.

STAND-INs: a short case with two bearings and one throw, the real one has more of both; the upper bearing halves are part of the cover; the cover is plainer, with a rib to hold it by; no nuts, the film ends with the cover on;
the person lifts the halves with two hooks, here the fingers do; sizes are estimates from the hands in the film; the places of the oil holes are ours, the film is too coarse to show them.
Checked 28 December, engine of the afternoon: doing nothing fails; the path (53 s) passes, also with 10 s rests at six of its nine pauses; the second half laid in the short way round fails on its oil hole alone; 25 mm aside at the first grip fails; no contact lost.
On the engine of the morning also: 10 s at the other three pauses, 60 s with a half over its seat, with the shaft over the bearings and with the cover over the studs, .3 mm aside at every part: all pass. With every part in place the ten times finer steps change nothing.
"""
import numpy as np

from engine.materials import loose

CASE, AXIS, BEAR, OIL = (.47, -.02), .060, .055, .004
SHAFT, TOP, HALVES = (.6778, .0303, 97., -74.), (.45, .20, 5.), [(.56, -.19, 10.), (.40, -.20, -12.)]


def turn(yaw, roll):
    """Quaternion: first rolled about the shaft's axis, then turned on the bench."""
    a, b = np.radians([yaw/2, roll/2]); return [np.cos(a)*np.sin(b), np.sin(a)*np.sin(b), np.sin(a)*np.cos(b), np.cos(a)*np.cos(b)]


scene = dict(
    task='crank_bearings',
    title='Put the crankcase together. In the end a bearing half lies in each of the two seats with its oil hole exactly over the oil hole of the seat, the crankshaft lies in both bearings with its long end in the notch of the case, and the other half of the case lies flat on it over all four studs',
    holding=.003, physics=dict(fixed_steps=1),
    objects=[
        dict(name='case', model='crankcase', at=[*CASE, .0001], **loose('metal', 1.6, glide=.3)),
        *[dict(name=f'half_{i+1}', model='bearing_half', at=[x, y, .0002], quat=turn(a, 180), **loose('metal', .16, glide=.25)) for i, (x, y, a) in enumerate(HALVES)],
        dict(name='shaft', model='crankshaft', at=[*SHAFT[:2], .0218], quat=turn(*SHAFT[2:]), **loose('metal', 1.0, glide=.25)),
        dict(name='top', model='crankcase_top', at=[*TOP[:2], .0002], yaw=TOP[2], **loose('metal', .7)),
        dict(name='table', model='key_table', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.47, -.60, .60), target=(.49, .0, .04), fov=45)],
)


def success(r):
    F, o = r.frame('case'); out = {}; used = []; place = lambda n: (F.T@r.frame(n)[0], F.T@(r.frame(n)[1]-o)-(0, 0, AXIS))      # everything as seen from the case, which is loose
    for side, word in ((-1, 'left'), (1, 'right')):      # which half lies in this seat, and where is its oil hole
        d, n = min((np.linalg.norm(place(n)[1]-(side*BEAR, 0, 0)), n) for n in ('half_1', 'half_2')); used.append(n)
        R, p = place(n); hole = p+R@np.array([OIL, 0, -.024])
        out['seated_'+word] = bool(d < .0015 and R[2, 2] > .97); out['oil_'+word] = bool(np.hypot(hole[0]-side*(BEAR+OIL), hole[1]) < .0035 and hole[2] < -.02)
    R, p = place('shaft'); out['shaft_in'] = bool(abs(p[0]) < .004 and np.hypot(*p[1:]) < .0015 and R[0, 0] > .9995)
    R, p = place('top'); out['top_down'] = bool(np.hypot(*p[:2]) < .0025 and abs(p[2]) < .001 and R[2, 2] > .9998 and R[0, 0] > .999)
    things = ('half_1', 'half_2', 'shaft', 'top')
    return dict(out, both=used[0] != used[1], stands=bool(F[2, 2] > .999), let_go=bool(min(np.linalg.norm(r.points(n, 'hand'), axis=1).min() for n in things) > .010), still=bool(max(r.speed(n) for n in things) < .01))
