"""Source: https://huggingface.co/datasets/IPEC-COMMUNITY/furniture_bench_dataset_lerobot (dataset) | 0–246 s | Licence: Apache-2.0 + MIT

Screw four legs into the corners of the upside-down desk top. FurnitureBench episode 1949, 0 to 246 s (Hugging Face IPEC-COMMUNITY/furniture_bench_dataset_lerobot, Apache-2.0), a Franka at the
same table; the parts are the makers' own meshes (MIT, models/furniture_bench/LICENSE).

The film: the top is pushed square against the front rail; each leg is gripped lying near its foot with the hand leaning 55 degrees, stood on its thread, let into its socket, and turned with five to seven new grips from above.
Measured: the front camera from the four big tags and the front rail (.4 pixels of 224), then every leg and the top from their corners on the picture of the first second (+-4 mm, +-2 degrees); lengths come out right within 5 mm.
In the film the hand sinks 14 mm while it turns, as here. Right rail: 10 mm further out than in the other two sims of this bench.
Thread: the makers' mesh, 9.375 mm a turn, two turns of a round bead, 12.16 mm radius in a bore of 12.5: .34 mm of air. No rule about threads: plain contacts, about 50 a leg (beads thinned
to a third of the points, off by .16 mm at most in the socket and .22 on the legs); from the second leg on they are more than the quick tick holds, so the sim goes on in the slower one (crowd.cu). The legs meet the thread 5.8 or 14.6 mm over their seat, depending on
how they are turned; let go before that they lean by up to 18 degrees and jam.
Guesses: weights (printed shells of .8 mm with 15 % filling), the legs' roll about their long axis (four equal sides), friction of printed plastic (that of all plastic here), the room.

THE PATH IS OURS, with the grips, leans and heights of the film; it turns by 180 degrees at a time.
"""
import numpy as np

from engine.materials import loose
from tools.run import path

LEGS = dict(leg1=((.4145, -.1915), 171.3), leg2=((.4395, -.1190), 164.9), leg3=((.4220, .0890), 188.1), leg4=((.4010, .1510), 155.9))      # middle of the foot, where the thread points
FOOT, SEAT = .04938, .06625                              # foot's end from the leg's middle; the leg's middle over the top's middle when its shoulder lies on the socket
TURN = .009375                                           # the thread's way per turn
POTS = [(x, y) for x in (-.08, .08) for y in (-.05, .05)]


def lying(foot, yaw):
    a = np.radians(yaw)
    return [foot[0]+FOOT*np.cos(a), foot[1]+FOOT*np.sin(a), .0011]


scene = dict(
    title='Screw the four white legs all the way into the four corners of the upside-down desk top, so that they stand upright, and let go', task='screw_in_desk_legs', exposure=1.5, clearance=.34,
    objects=[
        dict(name='bench', model='black_bench', at=[0, 0, 0]),
        dict(name='front_rail', model=('wide_rail', dict(length=.41)), at=[.6557, -.02, 0], yaw=90),
        dict(name='right_rail', model=('wide_rail', dict(length=.15)), at=[.5699, .1655, 0]),
        dict(name='left_rail', model=('wide_rail', dict(length=.15)), at=[.5699, -.2025, 0]),
        dict(name='top', model='desk_top', at=[.5385, -.019, .0001], yaw=107.3, **loose('plastic', .173)),
        *[dict(name=n, model=('desk_leg', dict(n=i+1)), at=lying(*q), yaw=q[1], **loose('plastic', .032)) for i, (n, q) in enumerate(LEGS.items())],
        dict(name='booth', model='green_booth', at=[0, 0, 0]),
    ],
    views=[dict(eye=(1.0275, -.0076, .245), target=(.563, -.0156, .0593), fov=38), dict(eye=(.62, -.55, .45), target=(.52, 0, .05), fov=45)],
)


def screwed(r, leg, i=-1):
    """How a leg stands in the desk top: (its socket or None, mm still open, mm beside the socket's axis, lean in degrees)."""
    (R, t), (Rt, tt) = r.frame(leg, i), r.frame('top', i)
    mid = (t+R[:, 2]*.015-tt) @ Rt
    lean = np.degrees(np.arccos(np.clip(-R[:, 0] @ Rt[:, 2], -1, 1)))
    d = [np.hypot(mid[0]-x, mid[1]-y) for x, y in POTS]
    k = int(np.argmin(d))
    return (k if d[k] < .003 else None), 1e3*(mid[2]-.015625-SEAT), 1e3*d[k], lean


def success(r):
    s = [screwed(r, n) for n in LEGS]
    return dict(
        each_in_its_socket=all(q[0] is not None for q in s) and len({q[0] for q in s}) == 4,
        screwed_home=max(q[1] for q in s) < 2.4,         # a quarter turn of the thread
        upright=max(q[3] for q in s) < 3,
        still=max(r.speed(n) for n in ('top', *LEGS)) < .02,
        **{f'open{i+1}_mm': q[1] for i, q in enumerate(s)}, **{f'lean{i+1}': q[3] for i, q in enumerate(s)},
    )


# ---- the path ----
Z = np.array([0, 0, 1.])


def rot(deg, a):
    a, w = np.asarray(a, float), np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3)+np.sin(w)*K+(1-np.cos(w))*K@K


TOP = np.array([.5702, -.0274, 90.])     # where the desk top lies once it is pushed against the rail
WAYS = [("leg2", 0, 0), ("leg3", 2, 0), ("leg1", 1, 0), ("leg4", 3, 0)]      # leg, socket, turned aside before it goes in. Far sockets first: the leaning hand comes from the arm's side


def socket(k):
    a = np.radians(TOP[2])
    x, y = POTS[k]
    return np.array([TOP[0]+x*np.cos(a)-y*np.sin(a), TOP[1]+x*np.sin(a)+y*np.cos(a), 0])


def hand(d, tilt):
    """The hand over a leg, its fingers leaning by tilt from straight down to the horizontal way d; jaws across d."""
    d, a = np.r_[np.asarray(d, float)[:2], 0], np.radians(tilt)
    d /= np.linalg.norm(d)
    y, z = (np.cos(a)*d+np.sin(a)*Z), np.cos(a)*Z-np.sin(a)*d
    return np.column_stack([np.cross(y, z), y, z])


def demo(ways=WAYS, press=.003, more=8., stroke=180., rate=100., late=100.):
    """The top is pushed against the rail; every leg is gripped at its foot, stood on its thread, let into its socket, and turned home from above."""
    k, t = [], 0.

    def to(dt, p, R, gap):
        nonlocal t
        t += dt
        k.append((t, np.array(p, float), R, gap))
    push = hand([-1, 0], 0)
    to(0, [.40, .020, .10], push, .03)
    to(.8, [.415, .030, .013], push, .0)
    to(1.6, [TOP[0]-.075-.0095, .030, .013], push, 0)
    to(.4, [TOP[0]-.075-.0095, .030, .013], push, 0)
    to(.5, [TOP[0]-.12, .030, .06], push, .03)
    for leg, pot, aside in ways:
        foot, yaw = LEGS[leg]
        d = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0])
        g = np.r_[foot, .0155]+d*.026
        A = hand(d, 55)
        B = rot(aside, Z) @ rot(-90, np.cross(d, Z)) @ A                     # hand and leg together: the thread comes down
        V = rot(35, B[:, 0]) @ B                         # then the hand from straight above
        c = socket(pot)
        home = np.array([c[0], c[1], .015625+SEAT+FOOT-.026])                # the grip when the leg stands home
        high = [0, 0, .045]
        h = (yaw+aside-TOP[2]-75) % 360/360*TURN+.0146   # so far is the leg from home when the threads meet
        h -= TURN if h > .0150 else 0
        rel = h-press
        to(1.0, g+[0, 0, .10], A, .06)
        to(.8, g, A, .06)
        to(.5, g, A, .029)
        to(.35, g, A, .029)
        to(.8, g+[0, 0, .12], A, .029)
        to(1.4, home+[0, 0, .07], B, .029)
        to(1.0, home+[0, 0, .022], B, .029)
        to(.9, home+[0, 0, rel], B, .029)
        to(.4, home+[0, 0, rel], B, .045)
        to(.8, home+high, B, .060)
        to(.6, home+high, V, .060)
        left = h/TURN*360+more
        while left > 1:
            turn = min(left, stroke)
            left -= turn
            to(.6, home+[0, 0, h], V, .060)
            to(.35, home+[0, 0, h], V, .029)
            to(.25, home+[0, 0, h], V, .029)
            n = int(np.ceil(turn/45))
            for i in range(1, n+1):
                h = max(h-TURN*turn/n/360, 0)
                to(turn/n/(rate if h > .0048 else late), home+[0, 0, h], rot(-turn*i/n, Z) @ V, .029)
            to(.35, home+[0, 0, h], rot(-turn, Z) @ V, .060)
            to(.4, home+high, rot(-turn, Z) @ V, .060)
            if left > 1:
                to(turn/2/150, home+high, rot(-turn/2, Z) @ V, .060)
                to(turn/2/150, home+high, V, .060)
        to(.5, home+[-.05, 0, .10], rot(-turn/2, Z) @ V, .060)
    to(.6, [.45, 0, .26], V, .060)
    to(.6, [.45, 0, .26], V, .060)
    return path(k)
