"""Source: https://huggingface.co/datasets/RekaAI/RekaDaily-10k-raw (dataset) | 838–895 s | Licence: Apache-2.0

a chain. Put the front wheel of a child's bicycle back into its fork and turn both axle nuts in by hand.

From RekaDaily, egocentric_household_tasks_imu, video 5207447c-6bcd-4f70-9b02-dcef9c340394, 838 to 895 s, uncut (Apache-2.0). Seen there: the bicycle stands upside down on saddle and handlebar on concrete. The wheel lies on the ground beside it. Two hands lift
it by its tyre, turn it upright and lower it into the fork (846 to 857 s); both nuts have stayed on the axle, only loosened, so both fork ends must go between hub and nut at once. Then fingers turn both nuts in, first both together, then one after the other
(858 to 895 s). The spanner comes later (905 s) and is not part of the task.
Sizes: wheel 400 mm (tyre of a 16 inch bicycle), hub 90 mm wide, axle taken as M10 x 1, nut 15 mm across flats with a flange; the usual ones for such a bicycle, seen to fit in the film, not measured. Guessed: fork ends 5 mm thick with slots of 10.6 mm, open upwards, 1 mm of
room on each side of the hub; nuts loosened until 9 mm are free, so about three turns each; bicycle 7.5 kg without its front wheel, wheel 1.3 kg.
STAND-INS: the hub does not turn on its axle, rear wheel, cranks and handlebar do not turn in the frame. The brake cables, chain and cloth over the rear tyre are fixed to the bicycle. No washers or working brakes. Hand tight only: a nut counts when it lies against the fork.
What is hard: the wheel lies on its side, on one end of its axle, and has to be turned upright in the air by its rim; (b) both ends of the axle must find their slots at once, each fork end between hub and nut; (a) the bicycle is loose and light and is pushed or lifted by every
clumsy move; each nut sits close to a fork tube and has to be turned from its own side of the bicycle, in several grips, with the hand lying level.
The path is ours, 78 s, with one arm: the nuts one after the other.
Engine: `fixed_steps`, because the axle in its slots (.6 mm of play) would else call for ten times finer steps all the time; three times faster, same ends. Two nuts turned hard against the fork hum by about .2 mm with every setting tried, but do not creep off within 60 s.
"""
import numpy as np
from scipy.optimize import brentq

from engine.compile import mat_quat
from engine.materials import loose

UP, INNER, OUTER, HUB, FACE, HIGH, END, AXLE = .560, .0460, .0510, .0450, .0540, .0100, .0680, .0050        # as in models/bicycle.py: the axle's height in the fork; the fork's plates between INNER and OUTER from the middle; hub; face of the loose nut; nut's height; the axle's end; its radius
PLAY, PITCH = .00016, .001


def low(a):                                              # how far the axle's end and the tyre reach below the wheel's middle when its axis leans by a
    s, c = np.sin(a), np.cos(a)
    return (END-.0004)*c+(AXLE-.0004)*s, .1775*s+np.hypot(.0225*s, .024*c)


LEAN = brentq(lambda a: np.subtract(*low(a)), 0, .6)     # the wheel lies on one end of its axle and on its tyre
s, c = np.sin(LEAN), np.cos(LEAN)
LYING = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])     # local x, the gap between two spokes that is held, towards the bicycle and up
WHEEL = np.array([-.42, -.14, low(LEAN)[0]+.0002])
FLIP = np.diag([1., -1, -1])


def on_axle(side, z):                                    # place of a nut on the lying wheel
    return dict(at=(WHEEL+LYING@[0, 0, side*z]).round(6).tolist(), quat=mat_quat(LYING if side > 0 else LYING@FLIP).round(7).tolist())


NUT = {**loose('metal', .012), 'roll': 1e-9, 'thread_mu': .15}

scene = dict(
    title='The bicycle stands upside down. Put its front wheel, which lies on the ground, back into the fork: the axle at the bottom of the open slots on both sides, each fork end between the hub and the nut of its side. Both nuts, loose on the axle now, '
    'are turned in by hand until they lie against the fork. The bicycle still stands upside down on its saddle and handlebar', task='rekadaily_bicycle_wheel', exposure=1.4, metric_contacts=True, physics=dict(fixed_steps=1, iterations=8),
    objects=[
        dict(name='bicycle', model='upturned_bicycle', at=[0, 0, .0001], **loose('rubber', 7.5)),
        dict(name='wheel', model='cycle_wheel', at=WHEEL.round(6).tolist(), quat=mat_quat(LYING).round(7).tolist(), **loose('rubber', 1.3), thread_mu=.15),
        dict(name='nut_a', model='cycle_nut', **on_axle(1, FACE), **NUT),
        dict(name='nut_b', model='cycle_nut', **on_axle(-1, FACE), **NUT),
        dict(name='yard', model='cycle_yard', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.75, -1.05, 1.05), target=(-.12, .02, .32), fov=46), dict(eye=(.40, -.45, .85), target=(0, 0, .55), fov=36)],
)


def success(r):
    B, b = r.frame('bicycle')
    W, w = r.frame('wheel')
    a, m = B.T@W[:, 2], B.T@(w-b)                        # the axle's direction and middle as the bicycle sees them
    a = a*np.sign(a[0])
    seat = {}
    for n, x in (('left', -(INNER+OUTER)/2), ('right', (INNER+OUTER)/2)):
        q = m+a*(x-m[0])/a[0] if abs(a[0]) > .2 else m+9
        seat[n] = float(q[2]-UP), float(abs(q[1]))
    gaps = {'left': 9., 'right': 9.}
    for n in ('nut_a', 'nut_b'):
        N, p = r.frame(n)
        p = B.T@(p-b)
        k = 'right' if p[0] > 0 else 'left'
        if (B.T@N[:, 2])[0]*p[0] > 0: gaps[k] = float(abs(p[0])-OUTER)
    hands = [r.frame(n)[1] for n in ('hand', 'hand2') if n in r.e.names]
    x = [r.states[-min(50, len(r.states)):, r.index(n), :3] for n in ('bicycle', 'wheel', 'nut_a', 'nut_b')]
    moved = max(float(np.linalg.norm(y-y[-1], axis=1).max()) for y in x)      # in the last half second. Not by speed: two nuts turned hard against the fork hum by a tenth of a millimetre
    out = {f'axle_in_{n}_slot': bool(abs(h) < .0012 and y < .0010) for n, (h, y) in seat.items()}
    out.update({f'{n}_nut_on_fork': -.0006 < g < .0005 for n, g in gaps.items()})
    out.update(bicycle_stands=r.tilt('bicycle') < 3, let_go=min(np.linalg.norm(r.points(n)-y, axis=1).min() for y in hands for n in ('wheel', 'nut_a', 'nut_b')) > .015, still=moved < .0015)
    return dict(out, left_axle_high_mm=1e3*seat['left'][0], right_axle_high_mm=1e3*seat['right'][0], left_gap_mm=1e3*gaps['left'], right_gap_mm=1e3*gaps['right'])
