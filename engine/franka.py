"""Fit hand paths to the Franka arm and compute its joint and link poses.

Hand frame as everywhere: origin between the pads, jaws along x, fingers along -z.
"""
import ctypes as C

import numpy as np

# Craig's convention, from Franka's documentation: a, d, alpha of joints 1..7, then the flange
A = np.array([0, 0, 0, .0825, -.0825, 0, .088])
D = np.array([.333, 0, .316, 0, .384, 0, 0])
ALPHA = np.array([0, -1, 1, 1, -1, 1, 1])*np.pi/2
LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
HIGH = np.array([2.8973, 1.7628, 2.8973, -.56, 2.8973, 3.7525, 2.8973])     # joint 4 could go to -.07, but at -.467 the arm is straight: beyond, it
                                                         # bends the wrong way and finds no way back; .1 before, it lacks 1 mm of its reach
SPEED = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
REST = np.array([0, -.4, 0, -2.2, 0, 1.9, .785])
PULL, ROOM = (1., 30.), 1.                               # per metre the hand moves, the elbow goes this part of its way to REST: the first number, and up to the second more the nearer a joint is to its end, from
                                                         # ROOM (rad) on. So the elbow turns by 21 degrees per metre (median of 998 paths; 24 in 651 DROID recordings) and gives way before a joint stops the hand.
                                                         # A hand that stands still keeps its elbow (.03 degrees/s in the recordings, median). It was 6 % a tick, moving or not: elbows swung on for seconds

GAP = .08                                                # widest opening of the jaws
c, s = np.cos(np.pi/4), np.sin(np.pi/4)
TOOL = np.eye(4)                                         # last joint -> hand frame
TOOL[:3, :3] = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
TOOL[:3, 3] = 0, 0, .107+.1034


def _ptr(x):
    return x.ctypes.data_as(C.c_void_p)


def links(q):
    """Poses of the seven link frames and of the hand, (..., 8, 4, 4), in the base frame."""
    q = np.asarray(q, float)
    out, t = np.zeros((*q.shape[:-1], 8, 4, 4)), np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4))
    for i in range(7):
        ct, st, ca, sa = np.cos(q[..., i]), np.sin(q[..., i]), np.cos(ALPHA[i]), np.sin(ALPHA[i])
        m = np.zeros((*q.shape[:-1], 4, 4))
        m[..., 0, 0], m[..., 0, 1], m[..., 0, 3] = ct, -st, A[i]
        m[..., 1, 0], m[..., 1, 1], m[..., 1, 2], m[..., 1, 3] = st*ca, ct*ca, -sa, -D[i]*sa
        m[..., 2, 0], m[..., 2, 1], m[..., 2, 2], m[..., 2, 3] = st*sa, ct*sa, ca, D[i]*ca
        m[..., 3, 3] = 1
        t = t @ m
        out[..., i, :, :] = t
    out[..., 7, :, :] = t @ TOOL
    return out


def gap(have, want):
    """Position error and rotation vector that take pose `have` to `want`."""
    r = want[..., :3, :3] @ np.swapaxes(have[..., :3, :3], -1, -2)
    v = np.stack([r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0], r[..., 1, 0]-r[..., 0, 1]], -1)/2
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = np.arctan2(n, (np.trace(r, axis1=-2, axis2=-1)[..., None]-1)/2)
    return want[..., :3, 3]-have[..., :3, 3], v*np.where(n > 1e-9, angle/np.maximum(n, 1e-9), 1)


def reach(q, want, steps=12, pull=.02, rest=REST, high=HIGH, hold=False):
    """Joint angles near q that bring the hand to `want`; damped least squares, inside the limits, away from their ends.
    hold: a joint that would pass its end stays there and the others do what is left, one after the other; else it is cut off afterwards."""
    q = np.array(q, float)
    for _ in range(steps):
        t = links(q)
        dp, dr = gap(t[..., 7, :, :], want)
        z, p = t[..., :7, :3, 2], t[..., :7, :3, 3]
        J = np.concatenate([np.cross(z, t[..., 7, None, :3, 3]-p), z*.25], -1)       # 0.25 m makes a radian comparable to a metre
        J = np.swapaxes(J, -1, -2)
        e = np.concatenate([dp, dr*.25], -1)[..., None]
        soft = 2e-5+.5*(e*e).sum(-2, keepdims=True)      # careful while far off: a place out of reach must not throw the arm about (Sugihara 2011)
        side = (pull*(rest-q)*[.3, 1, .3, 1, .3, 1, .3])[..., None]
        stuck = np.zeros(side.shape, bool)
        for _ in range(7):
            JT = np.where(stuck, 0, np.swapaxes(J, -1, -2))
            dq = side+JT @ np.linalg.inv(np.swapaxes(JT, -1, -2) @ JT+soft*np.eye(6)) @ (e-J @ side)
            end = np.clip(q+dq[..., 0], LOW+.02, high-.02)[..., None]-q[..., None]
            over = np.where(stuck, 0, np.abs(end-dq))
            if not hold or not (over > 1e-9).any():
                break
            worst = (over == over.max(-2, keepdims=True)) & (over > 1e-9)
            stuck, side = stuck | worst, np.where(worst, end, side)
        dq = dq[..., 0]
        q = np.clip(q+within(dq, .25), LOW+.02, high-.02)
    return q


def step(q, near, want, most, rest=REST, high=HIGH):
    """One tick of the arm at joints q: towards `want`, from the posture `near`, no joint faster than `most`. At the end of a joint the plain way can jump to and fro by centimetres
    every tick, and what the hand holds would creep out of it: where it stays over 1 mm off and brings the hand no nearer, the way that holds such a joint is taken, if that is better (engine/cuda/path.cu does the same)."""
    far = lambda x: sum((k*v**2).sum(-1) for k, v in zip((1, .25*.25), gap(links(x)[..., 7, :, :], want)))
    tight = np.clip(1-np.minimum(near-LOW, high-near).min(-1)/ROOM, 0, 1)
    pull = np.minimum(.02, (PULL[0]+PULL[1]*tight)/3*np.sqrt(far(near)))[..., None]
    ways = [q, *(q+within(reach(near, want, 3, pull, rest, high, h)-q, most) for h in (False, True))]
    now, plain, held = map(far, ways)
    return np.where(((plain >= 1e-6) & (plain >= now) & (held < plain))[..., None], ways[2], ways[1])


def within(dq, most):
    """A step shortened until no joint turns further than `most`. All joints together: cut one by one, the hand would leave its way."""
    return dq*np.minimum(1, (most/np.maximum(np.abs(dq), 1e-12)).min(-1, keepdims=True))


def reaches(base, goals, room=.05):                       # 5 cm: a start is moved by up to 2 and tilted by 8 degrees
    """How far, in metres, the hand stays from goals (n, 7+) and from places `room` around them, at worst, with the arm on bases (n, 4, 4)
    or one for all; and its joint angles at the goals."""
    n, back = len(goals), np.linalg.inv(np.broadcast_to(base, (len(goals), 4, 4)))
    around = np.concatenate([np.zeros((1, 3)), room*np.eye(3), -room*np.eye(3)])
    want = np.repeat(matrix(np.asarray(goals, float))[:, None], 7, 1)
    want[..., :3, 3] += around
    want = back[:, None] @ want
    q = reach(np.tile(REST, (n, 7, 1)), want, 80)
    return np.linalg.norm(links(q)[..., 7, :3, 3]-want[..., :3, 3], axis=-1).max(1), q[:, 0]


def matrix(g):
    """(..., 7+) position and xyzw -> 4x4."""
    x, y, z, w = np.moveaxis(g[..., 3:7], -1, 0)
    m = np.zeros((*g.shape[:-1], 4, 4))
    m[..., :3, :3] = np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                               2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*g.shape[:-1], 3, 3)
    m[..., :3, 3], m[..., 3, 3] = g[..., :3], 1
    return m


def base_pose(b):
    """x, y, z, yaw -> 4x4."""
    b = np.asarray(b, float)
    m = np.zeros((*b.shape[:-1], 4, 4))
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = np.cos(b[..., 3]), -np.sin(b[..., 3]), np.sin(b[..., 3]), np.cos(b[..., 3])
    m[..., 2, 2], m[..., 3, 3], m[..., :3, 3] = 1, 1, b[..., :3]
    return m


def poses(m):
    """4x4 -> (..., 7) position and xyzw."""
    r = m[..., :3, :3]
    xx, yy, zz = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    q = np.stack([np.stack([1+xx-yy-zz, r[..., 0, 1]+r[..., 1, 0], r[..., 0, 2]+r[..., 2, 0], r[..., 2, 1]-r[..., 1, 2]], -1),
                  np.stack([r[..., 0, 1]+r[..., 1, 0], 1-xx+yy-zz, r[..., 1, 2]+r[..., 2, 1], r[..., 0, 2]-r[..., 2, 0]], -1),
                  np.stack([r[..., 0, 2]+r[..., 2, 0], r[..., 1, 2]+r[..., 2, 1], 1-xx-yy+zz, r[..., 1, 0]-r[..., 0, 1]], -1),
                  np.stack([r[..., 2, 1]-r[..., 1, 2], r[..., 0, 2]-r[..., 2, 0], r[..., 1, 0]-r[..., 0, 1], 1+xx+yy+zz], -1)], -2)
    n = np.linalg.norm(q, axis=-1)
    q = np.take_along_axis(q, n.argmax(-1)[..., None, None], -2)[..., 0, :]
    return np.concatenate([m[..., :3, 3], q/np.linalg.norm(q, axis=-1, keepdims=True)], -1)


def same(x):
    """Without the last digits. numpy finds others for one copy than for four and on another processor, and in a tight fit they grow until the thing ends elsewhere."""
    return np.round(x, 9)


class Arm:
    """Joint angles of one arm per environment. It goes where the hand is told to be, as far as its joints and their speed allow."""

    def __init__(self, batch, base, q=REST, speed=1., pedestal=True, view=None):       # view: where the camera stands, kept with the arm (tools/view.py)
        self.base = np.broadcast_to(same(base_pose(base)), (batch, 4, 4))
        self.inverse, self.near, self.speed = same(np.linalg.inv(self.base)), np.broadcast_to(np.asarray(q, float), (batch, 7)), speed
        self.mount = poses(TOOL)                         # the hand, seen from the last joint
        self.under = np.broadcast_to(same(poses(self.base)) if pedestal else [0, 0, -9, 0, 0, 0, 1], (batch, 7))

    def place(self, goals):
        """Goals (batch, 1, 8) the arm can reach, and for its base, links and pedestal the poses that go with them, (batch, 9, 8), with every
        link's joint angle in the last place. The engine lets the arm follow the hand, which may not get there (engine/cuda/arm.h)."""
        t = self.base[:, None] @ np.concatenate([np.broadcast_to(np.eye(4), (len(self.q), 1, 4, 4)), links(self.q)], 1)
        out = np.concatenate([poses(t), np.zeros((*t.shape[:2], 1))], -1)
        hand = out[:, 8:].copy()
        hand[..., 7] = np.minimum(goals[..., 7], GAP)
        out[:, 8, :7], out[:, 1:8, 7] = self.under, self.q
        return hand.astype(np.float32), out.astype(np.float32)

    def start(self, goals):
        self.q = same(reach(self.near, self.inverse @ matrix(goals[:, 0].astype(float)), 80))
        return self.place(goals)

    def move(self, goals, dt=.01):
        go = goals[:, 0, 7] > -1                         # the others wait
        self.q[go] = step(self.q[go], self.q[go], self.inverse[go] @ matrix(goals[go, 0].astype(float)), SPEED*self.speed*dt)
        return self.place(goals)

    def along(self, goals, lib):
        """`move` for many ticks, (ticks, batch, 1, 8), in the engine's library: (ticks, batch, 10, 8), the hand and then what `place` gives for the arm."""
        g = np.ascontiguousarray(goals, np.float32)
        fixed = np.concatenate([A, D, np.cos(ALPHA), np.sin(ALPHA), LOW, SPEED*self.speed*.01, TOOL.ravel(), PULL, [ROOM]])
        self.q = np.ascontiguousarray(self.q, float)
        out = np.empty((*g.shape[:2], 10, 8), np.float32)
        lib.mesh_arm(len(g), g.shape[1], *map(_ptr, (g, fixed, self.limits(), REST, *(np.ascontiguousarray(x, float) for x in (self.base, self.inverse, self.under)))), C.c_double(self.widest()), _ptr(self.q),
                     *self.recorded(), _ptr(out))
        return out

    def limits(self):
        return HIGH

    def widest(self):
        return GAP

    def recorded(self):
        return 0, None, None, None, None, None


class Recorded(Arm):
    """The arm of a DROID recording, whose base may lean a little. Told to go where the recorded hand went, it takes the recorded joint angles, exactly;
    told something else, it goes there from the recorded posture. Jaws of a Robotiq 2F-85."""

    def __init__(self, batch, path):
        from models.robotiq import OPEN, TOOL as ROBOTIQ
        super().__init__(batch, (0, 0, 0, 0), speed=2., pedestal=False)
        z = np.load(path)
        self.path, self.open = z['q'].astype(float), OPEN
        self.high = np.maximum(HIGH, self.path.max(0)+.03)    # some people stretch joint 4 further than HIGH: their hand must still be followed exactly
        self.base = np.broadcast_to(z['base'], (batch, 4, 4))
        self.inverse = same(np.linalg.inv(self.base))
        self.tool, self.back = np.linalg.inv(TOOL) @ ROBOTIQ, np.linalg.inv(ROBOTIQ) @ TOOL
        self.hands, self.mount = links(self.path)[:, 7], poses(TOOL @ self.tool)

    def find(self, want, k, ahead):
        """Which recorded moment is it? The nearest pose among the next few, or, at the start, among all."""
        i = np.minimum(k[:, None]+np.arange(ahead), len(self.path)-1)
        h = self.hands[i]
        far = np.linalg.norm(h[..., :3, 3]-want[:, None, :3, 3], axis=-1)+.1*np.linalg.norm(h[..., :3, :3]-want[:, None, :3, :3], axis=(-1, -2))
        return i[np.arange(len(i)), (far+1e-7*np.arange(i.shape[1])).argmin(1)]

    def place(self, goals):
        hand, out = super().place(goals)
        hand[:, 0, :7] = poses(self.base @ links(self.q)[:, 7] @ self.tool)
        hand[..., 7] = np.minimum(goals[..., 7], self.open)
        return hand, out

    def start(self, goals):
        want = self.inverse @ matrix(goals[:, 0].astype(float)) @ self.back
        self.k = self.find(want, np.zeros(len(goals), int), len(self.path))
        self.q = same(reach(self.path[self.k], want, 80, rest=self.path[self.k], high=self.high))
        return self.place(goals)

    def move(self, goals, dt=.01):
        go = goals[:, 0, 7] > -1
        want = self.inverse[go] @ matrix(goals[go, 0].astype(float)) @ self.back
        k = self.find(want, self.k[go], 6)
        self.q[go] = step(self.q[go], self.q[go]+self.path[k]-self.path[self.k[go]], want, SPEED*self.speed*dt, self.path[k], self.high)
        self.k[go] = k
        return self.place(goals)

    def limits(self):
        return self.high

    def widest(self):
        return self.open

    def recorded(self):
        self.k = np.ascontiguousarray(self.k, np.int32)
        self.of = [np.ascontiguousarray(x, float) for x in (self.path, self.hands, self.back, self.tool)]
        return len(self.path), *map(_ptr, self.of), _ptr(self.k)


FLIP = np.diag([-1., -1., 1., 1.])                       # the same grasp with the jaws swapped


def follow(goals, bases, flips, every=5):
    """Track a path (ticks, 8) from many bases at once. Returns joint paths (points, tries, 7) and errors in mm and degrees."""
    pick = np.unique(np.r_[np.arange(0, len(goals), every), len(goals)-1])
    want = matrix(goals[pick])[:, None] @ np.where(np.asarray(flips)[:, None, None], FLIP, np.eye(4))
    inv = np.linalg.inv(base_pose(bases))
    want = inv @ want
    middle = want[len(want)//2]
    # Several starting postures at the middle of the path; the best one is then carried to both ends.
    start, best = None, None
    for turn in (0, 1.2, -1.2):
        for wrist in (.785, -1.2, 2.4):
            q = np.tile(REST, (len(bases), 1))
            q[:, 0], q[:, 2], q[:, 6] = np.arctan2(middle[:, 1, 3], middle[:, 0, 3])-turn*.5, turn, wrist
            q = reach(q, middle, 60)
            dp, dr = gap(links(q)[:, 7], middle)
            room = np.minimum(q-LOW, HIGH-q).min(-1)
            cost = np.linalg.norm(dp, axis=-1)+.25*np.linalg.norm(dr, axis=-1)-.02*np.minimum(room, .3)
            better = np.ones(len(q), bool) if best is None else cost < best
            start = q if start is None else np.where(better[:, None], q, start)
            best = cost if best is None else np.where(better, cost, best)
    Q = np.zeros((len(want), len(bases), 7))
    m = len(want)//2
    for way in (range(m, len(want)), range(m, -1, -1)):
        q = start
        for i in way:
            q = Q[i] = reach(q, want[i], 6)
    dp, dr = gap(links(Q)[:, :, 7], want)
    return pick, Q, 1e3*np.linalg.norm(dp, axis=-1), np.degrees(np.linalg.norm(dr, axis=-1))


def places(goals, blocked=None):
    """Places for the arm, best first: summaries of those that follow the path furthest and with the least haste.
    blocked(base, Q) says which tries put the arm inside the furniture, and which need a pedestal."""
    p = goals[:, :3]
    mid = (p.min(0)+p.max(0))/2
    bases, flips = [], []
    for r in (.35, .45, .55, .65, .75):
        for a in np.radians(np.arange(-180, 180, 30)):   # seen from the path; -90 is where the person stands
            for z in (-.55, -.4, -.25, -.1, .05):
                for flip in (0, 1):
                    bases.append([mid[0]+r*np.cos(a), mid[1]+r*np.sin(a), mid[2]+z, a+np.pi]); flips.append(flip)
    bases, flips = np.array(bases), np.array(flips)
    found = rank(goals, bases, flips, blocked)
    dice = np.random.default_rng(0)
    for spread in (1, .6, .35):                          # nothing yet: look closer around the best ones
        if found[0]['share'] > .995 and found[0]['inside'] < .01:
            break
        top = [f for f in found if f['inside'] < .02][:12] or found[:12]
        near = np.repeat([f['base'] for f in top], 40, 0)
        near[:, :3] += dice.uniform(-.14, .14, (len(near), 3))*spread
        near[:, 3] += dice.uniform(-1.6, 1.6, len(near))*spread
        found = merge(found, rank(goals, near, np.repeat([f['flip'] for f in top], 40), blocked))
    return found


def merge(a, b):
    return sorted(a+b, key=lambda f: (round(f['inside'], 2), -round(f['share'], 2), min(f['slow_down'], 9)-f['room_deg']/30))


def rank(goals, bases, flips, blocked):
    pick, Q, mm, deg = follow(goals, bases, flips, 10)
    share = ((mm < 5) & (deg < 3)).mean(0)
    step = np.diff(pick)[:, None, None]/100
    rush = (np.abs(np.diff(Q, axis=0))/step/SPEED).max((0, 2))        # over 1: the path must be slowed down this much
    room = np.minimum(Q-LOW, HIGH-Q).min((0, 2))
    inside, stand = blocked(bases, Q) if blocked else (np.zeros(len(bases)), np.ones(len(bases), bool))
    ways = int((share > .995).sum())
    return [dict(share=round(float(share[k]), 3), inside=round(float(inside[k]), 3), worst_mm=round(float(mm[:, k].max()), 1), worst_deg=round(float(deg[:, k].max()), 1),
                 slow_down=round(float(rush[k]), 2), room_deg=round(float(np.degrees(room[k])), 1), base=bases[k].round(4).tolist(), flip=int(flips[k]),
                 pedestal=bool(stand[k]), start=Q[0, k].round(4).tolist(), places=ways, widest_mm=round(1e3*float(goals[:, 7].max()), 1))
            for k in np.lexsort((np.minimum(rush, 9)-2*np.minimum(room, .3), -share.round(3), inside.round(3)))]


class PairArms:
    """Two independent IK paths on one clock. Targets are hands first, then nine links per side."""
    def __init__(self, batch, arms):
        self.arms = [Arm(batch, **spec) for spec in arms]
        self.mount = self.arms[0].mount

    def start(self, goals):
        pairs = [a.start(goals[:, i:i+1]) for i, a in enumerate(self.arms)]
        return tuple(np.concatenate(group, axis=1) for group in zip(*pairs))

    def along(self, goals, lib):
        paths = [a.along(goals[:, :, i:i+1], lib) for i, a in enumerate(self.arms)]
        return np.concatenate([p[:, :, part] for part in (slice(1), slice(1, None)) for p in paths], axis=2)
