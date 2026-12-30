"""Source: https://epic-kitchens.github.io/2024 (dataset) | 27:11–28:57 | Licence: CC BY-NC 4.0

a chain of five. The left side of a gas hob is put together again after washing up: ring, cap, ring, cap, grate.

From EPIC-KITCHENS-100, P22_109, clips 643 to 679, 27:11 to 28:57 (CC BY-NC 4.0). Seen there: the toothed metal rings and black enamel caps come out of the dish rack, are put together, one is taken apart again (27:36), they are set
into the open burners of a steel hob with one hand, then the two wire grates come from the sink; each back block has a groove across for a grate's rear bar and a slot from the front for its long rod; the left grate is moved about for four
seconds before it sits.
Sizes: hob 740 x 510 mm as usual for five burners, from it by eye the grate 242 x 448 mm, the rings about 68 mm, their bore 14 mm. Guessed: the white ignition pin (4.2 mm) and the ring's notch (6 mm), the play of ring (.5 mm) and cap (.8 mm)
to each side, rods (8 and 6 mm), the groove (.5 mm to each side of the bar, 1 mm to each side of the rod), heights, weights, friction.
Different from the film: rings and caps lie on the steel, the grate on the worktop beside the hob, instead of in the dish rack and the sink; the caps lie right side up; only the left half (film: five burners, two grates); the ring's teeth
are painted.
What is hard: a ring turned some degrees too far stands on the pin; the cap then lies in it all the same and only millimetres too high; the notch faces another way on each burner; a grate 4 mm too far back lies flat in front with its
rear bar on top of the block, 9 mm too high; the grate comes last, over everything, so an early fault is under it. The path is ours, 33 s.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

SIDE, BACK, HIGH, LONG, HALF = .245, .205, .018, .440, .117      # as in models/pressure_cooker.py
CUPS = ((-.245, .110, 150.), (-.245, -.095, 215.))       # the open cups: middle, and where the ignition pin stands (degrees)
SEAT, RIM = .0035, .0080                                 # height of a cup's seat; a ring's body
LIE = .0030                                              # a ring lies on the steel so high, a cap .0025
TOP = -.0061                                             # worktop


def turn(axis, deg):
    a, t = np.asarray(axis, float), np.radians(deg)/2
    return quat_mat(np.r_[a*np.sin(t), np.cos(t)])


RINGS = dict(ring_1=(-.066, -.195, 60.), ring_2=(.060, -.105, -75.))
CAPS = dict(cap_1=(.030, -.195), cap_2=(-.082, -.100))
GRATE = np.array([-.516, .205, TOP+.0043]), turn([0, 0, 1], -2) @ turn([1, 0, 0], -np.degrees(np.arcsin(.014/.440)))

scene = dict(
    title='Put the left side of the gas hob together again: on both open burners a metal ring flat on its seat with the white ignition pin in its notch, a black cap flat in each ring, and over them the wire grate, its rear bar down in the groove of the left black block and its front bar flat on the steel; let go of everything',
    task='epic_P22_109_653_679', exposure=1.3, clearance=1.,
    objects=[
        dict(name='grate', model='grate', at=GRATE[0].tolist(), quat=mat_quat(GRATE[1]).tolist(), **loose('metal', .72)),
        *[dict(name=n, model='aluminium_ring', at=[x, y, LIE], yaw=a, **loose('metal', .060)) for n, (x, y, a) in RINGS.items()],
        *[dict(name=n, model='black_ring_cap', at=[*p, .0025], **loose('metal', .065)) for n, p in CAPS.items()],
        dict(name='hob', model='hob', at=[0, 0, 0]),
        dict(name='room', model=('shell', dict(half=(2.0, 2.0), floor=-.906, high=1.5, back=.40, rgb=(.80, .78, .72))), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.42, -.62, .60), target=(-.22, .0, .02), fov=55), dict(eye=(-.36, -.10, .24), target=(-.245, .19, .02), fov=50)],
)


def success(r):
    R, t = r.frame('grate')
    p = lambda x, y, z: R @ [x, y, z]+t
    front = [p(s*(HALF-.03), -LONG, -.014)[2]-.004 for s in (-1, 1)]
    y = r.frame('hand')[1]

    def seated(names, x, y, z, side, high):
        """one of these lies there: beside, height and lean within bounds"""
        e = [(np.linalg.norm(q[:2]-[x, y]), abs(q[2]-z), np.degrees(np.arccos(np.clip(A[2, 2], -1, 1)))) for A, q in map(r.frame, names)]
        a = min(e, key=lambda v: v[0])
        return bool(a[0] < side and a[1] < high and a[2] < 1.5), 1e3*float(a[0]), 1e3*float(a[1])
    rings = [seated(RINGS, x, y, SEAT, .0012, .0006) for x, y, _ in CUPS]
    caps = [seated(CAPS, x, y, SEAT+RIM, .0022, .0006) for x, y, _ in CUPS]
    loose_ = ['grate', *RINGS, *CAPS]
    return dict(rings=all(a[0] for a in rings), caps=all(a[0] for a in caps), rear_bar_in_the_block=abs(t[0]+SIDE) < .003 and abs(t[1]-BACK) < .0015 and abs(t[2]-HIGH) < .0012, front_bar_flat=max(map(abs, front)) < .0015,
                still=max(r.speed(n) for n in loose_) < .02, released=min(np.linalg.norm(r.points(n)-y, axis=1).min() for n in loose_) > .02,
                **{f'{n}_{i}_{w}_mm': a[k] for n, l in (('ring', rings), ('cap', caps)) for i, a in enumerate(l, 1) for k, w in ((1, 'side'), (2, 'high'))}, side_mm=1e3*(t[0]+SIDE), back_mm=1e3*(t[1]-BACK), high_mm=1e3*(t[2]-HIGH), front_mm=1e3*max(front, key=abs))
