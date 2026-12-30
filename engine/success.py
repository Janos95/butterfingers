"""Load a scene and check grips, support and final poses for its success rule."""
import importlib
import numpy as np
from engine.compile import quat_mat


ROUND = np.stack([np.cos(np.arange(36)*np.pi/18), np.sin(np.arange(36)*np.pi/18)])
WIDE = .0799                                             # m: jaws this far apart are open (.08). A bun of 79.7 mm is held


def find(name):
    return importlib.import_module(f'sims.{name}.{name}')


def between(r, thing, s):
    """Whether the thing is between the closed jaws in state s (of all bodies): it reaches from one finger to the other, on at least two spots of 4 mm. The fingers hold from their
    very ends (9 mm before the middle of the pads) to 4 cm behind it: a pan by its handle's upper edge, a tray by its rim and a pan whose handle lay deeper than the pads count."""
    e, i, h = r.e, r.index(thing), r.e.hands[0]
    gap = s[h, 13]
    if not .0015 < gap < WIDE or np.linalg.norm(s[i, :3]-s[h, :3]) >= 1:
        return False
    skin = e.__dict__.setdefault('skin', {})
    if i not in skin:
        skin[i] = surface(e, i, 200000).astype(np.float32)
    p = ((skin[i] @ quat_mat(s[i, 3:7]).T.astype(np.float32)+s[i, :3]-s[h, :3]) @ quat_mat(s[h, 3:7]).astype(np.float32))
    p = p[(np.abs(p[:, 1]) < .008) & (p[:, 2] > -.0085) & (p[:, 2] < .040) & (np.abs(p[:, 0]) < gap/2+.002)]
    return len(p) > 0 and all(len(np.unique(np.floor(p[way*p[:, 0] > gap/2-.0025][:, 1:]/.004), axis=0)) > 1 for way in (-1, 1))


def taken(r, thing, up=.03, every=5):
    """Taken off or out, not knocked: at some moment it was `up` metres higher than at the start and `between` the jaws, or, held by the tips only, came along
    with the hand: 2 cm in .3 s without moving more than 3 mm in it."""
    z = r.track(thing)[:, 2]
    for i in range(0, len(z), every):
        if z[i]-z[0] > up:
            if between(r, thing, r.states[i].astype(np.float32)):
                return True
            look = [k for k in range(i, i+31, 10) if k < len(z)]
            at = np.array([r.local(r.frame(thing, k)[1], 'hand', k) for k in look])
            if len(look) == 4 and np.ptp(at, axis=0).max() < .003 and np.linalg.norm(r.track(thing)[look[-1]]-r.track(thing)[i]) > .02 \
                    and nearest(r, thing, i)[1] < .02:
                return True
    return False


def in_hand(r, thing, every=5):
    """How far (m) the hand has carried a thing: its way while it was `between` the jaws, or off its place by 1 cm in height, at the finger tips and at rest seen from them. What is shoved, tipped
    or knocked has none."""
    p = r.track(thing)[::every].astype(float)
    s = r.states[::every].astype(np.float32)
    held = {}

    def grip(k):
        if k not in held:
            held[k] = between(r, thing, s[k])
        return held[k]
    way = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return float(sum(way[k] for k in np.flatnonzero(way > 5e-4) if grip(k) and grip(k+1) or at_tips(r, thing, p, k, every)))


def nearest(r, thing, i):
    """The mesh point of a thing nearest to the line from finger tip to finger tip at tick i: its number, how far it is, and where, seen from the hand."""
    q, gap = r.points(thing, 'hand', i), r.states[i, r.e.hands[0], 13]
    far = np.linalg.norm(np.column_stack([np.maximum(np.abs(q[:, 0])-gap/2, 0), q[:, 1:]]), axis=1)
    n = far.argmin()
    return n, far[n], q[n]


def at_tips(r, thing, p, k, every):
    """Is it at the finger tips from the k-th place in p to the next, 1 cm over its start? At rest seen from the hand is the point of it nearest to the fingers: a bottle held by its neck swings, and its
    middle with it (164 mm of 40 cm were not counted as carried), and so does a frame held by its border. Nearest to the line from tip to tip, not to its middle: a mug as wide as the open jaws and
    a roll of tape held from inside its hole are 4 cm from there."""
    if min(p[k, 2], p[k+1, 2])-p[0, 2] < .01:
        return False
    n, far, q = nearest(r, thing, k*every)
    return far < .02 and np.abs(q-r.local(r.points(thing, i=(k+1)*every)[n], 'hand', (k+1)*every)).max() < .002


def last_hold(r, thing, every=5, least=.02):
    """The moment at which the hand last had the thing in its jaws, or at the finger tips off its place, and took it along for 2 cm; 0 if it never did."""
    p, s = r.track(thing)[::every].astype(float), r.states[::every].astype(np.float32)

    def has(k):
        return between(r, thing, s[k]) or k+1 < len(p) and at_tips(r, thing, p, k, every)
    end = None
    for k in range(len(p)-1, -1, -1):
        if has(k):
            end = k if end is None else end
            if np.linalg.norm(p[k]-p[end]) > least:      # far enough: this hold it was; back to where it began
                while k > 0 and has(k-1):
                    k -= 1
                return k*every
        else:
            end = None
    return 0


def laid(r, thing, every=4):
    """Laid down, not knocked over: at some moment of its way from standing to lying, 30 to 60 degrees tilted, it was `between` the jaws."""
    s = r.states[::every].astype(np.float32)
    q = s[:, r.index(thing), 3:7]
    up = 1-2*(q[:, 0]**2+q[:, 1]**2)                     # cosine of the tilt
    return any(between(r, thing, s[k]) for k in np.flatnonzero((up > .5) & (up < .866)))


def reach(p, m=0.):
    """How far points spread in 36 directions."""
    return (p[:, :2] @ ROUND).max(0)+m


JUST = .12                                               # largest gap between the footprints in any of the 36 directions, metres


def rests(r, thing, slack=.002):
    """Does a thing stand or lie on what is under it by itself, not propped on or leaning against another one? Then its centre of mass is over the part it stands on: its points within 3 mm of the
    lowest one. A knife with its point on the table and its blade on the mouse is out. For training tasks (tools.run.judge); `success`, which the tests share, only asks that the lowest point is on
    the table. Of 15,022 saved ends 104 fall. A small block that leans at 25 to 45 degrees still passes: it stands almost on its edge."""
    p, (turn, at) = r.points(thing), r.frame(thing)
    com = r.e.bodies[r.index(thing)].get('com')
    c = (turn @ np.array(com)+at if com is not None else (p.min(0)+p.max(0))/2)[:2]
    return bool((c @ ROUND < reach(p[p[:, 2] < p[:, 2].min()+.003], slack)).all())


def lean(r, n):
    """Degrees by which a thing leans more or otherwise than at the start; turning on the spot is no leaning."""
    up = r.frame(n, 0)[0].T[:, 2]                        # what pointed up at the start, as the thing sees it
    return np.degrees(np.arccos(np.clip((r.frame(n)[0] @ up)[2], -1, 1)))


def settled(r, thing):
    """For one-task sims: the thing stands or lies by itself, however it lies. `rests` alone is a matter of millimetres for what has a small foot (a measuring scoop with its handle, a donut that rocks): so upright
    within 12 degrees, or as it stood at the start, is enough too."""
    return bool(r.tilt(thing) < 12 or lean(r, thing) < 12 or rests(r, thing))


def other_first(r, up=.03, before=.3):
    """Was another thing lifted 3 cm before the right one was (or while that never was)? 1 or 0, None where it means nothing. Only a number in a try's record (tools.run.judge), no part of the rule:
    that compares the end with the start, so a policy that takes up one thing after the other until it finds the right one would show nowhere. What rises with the right thing (an egg in a cup) does not count."""
    t = next(iter(getattr(r.e.sim.success, 'args', ())), None)
    if not isinstance(t, dict) or not t.get('thing') or t['goal']['do'] == 'joint':
        return None
    end = len(r.states)

    def when(n):
        z = r.track(n)[:, 2] > r.track(n)[0, 2]+up
        return int(z.argmax()) if z.any() else end
    right = when(t['thing'])
    return float(any(when(b['name']) < (right-100*before if right < end else end) for b in r.e.bodies if b['kind'] == 'free' and b['name'] != t['thing']))


def pinched(r, thing):
    """Held by the finger tips at the end: both fingers touch it, be it at one spot each. `between` wants more of the pads. What lies on the fingers is not held."""
    s = r.states[-1].astype(float)
    gap = s[r.e.hands[0], 13]
    p = r.points(thing, 'hand')
    p = p[(np.abs(p[:, 1]) < .012) & (p[:, 2] > -.015) & (p[:, 2] < .014) & (np.abs(p[:, 0]) < gap/2+.002)]
    return .0015 < gap < WIDE and all((way*p[:, 0] > gap/2-.003).any() for way in (-1, 1))


def in_jaws(r, thing):
    """For one-task sims: is it held at the end, wherever the hand took it? A photo frame may be held by its border, up to 1 cm deeper between the fingers than their pads, and a lamp by its shade; no text says where."""
    i, s = r.index(thing), r.states[-1]
    gap = s[r.e.hands[0], 13]
    p = surface(r.e, i, 20000) @ quat_mat(s[i, 3:7].astype(float)).T+s[i, :3]
    p = r.local(p, 'hand')
    p = p[(np.abs(p[:, 1]) < .012) & (p[:, 2] > -.025) & (p[:, 2] < .024) & (np.abs(p[:, 0]) < gap/2+.004)]
    return bool(pinched(r, thing) or .0015 < gap < WIDE and all((way*p[:, 0] > gap/2-.003).sum() > 9 for way in (-1, 1)))


def stacked(r, names, aside, step):
    """For one-task sims: do they stand in one another, in whatever order? No text says which one is the lowest. Each less than `aside` beside the one below and higher by `step` (from, to), m.
    Returns (the names from the lowest up, the check, the steps in m)."""
    names = sorted(names, key=lambda n: r.frame(n)[1][2])
    d = np.diff([r.frame(n)[1] for n in names], axis=0)
    return names, bool((np.hypot(d[:, 0], d[:, 1]) < aside).all() and (step[0] < d[:, 2]).all() and (d[:, 2] < step[1]).all()), d[:, 2].tolist()


EVERY = 4                                                # ticks between looks at the demonstration's contacts
FORCE = .5                                               # N on either side: less is a touch


def gripped(e, rows, state):
    """The free bodies between closed jaws, {thing: hand}: both jaws press on it, or one does and the other presses against it through
    other things (two books at once). What only lies on a gripped thing is not gripped.
    rows: Engine.contacts, state: (bodies, 14)."""
    free, out = [b['kind'] == 'free' for b in e.bodies], {}
    for h, hand in enumerate(e.hands):
        x = quat_mat(state[hand, 3:7])[:, 0]
        press, side = {}, {}
        for r in rows:
            a, b, n, f = int(r[0]), int(r[1]), float(r[5:8] @ x), float(r[8])*e.params['substeps']/e.params['dt']
            if e.bodies[a]['kind'] == 'gripper':
                a, b, n = b, a, -n                       # now the normal points from the jaw into the thing
            if not free[a] or abs(n) < .5:
                continue
            if free[b]:
                press[a, b] = press.get((a, b), 0.)+f
            elif e.names[b].startswith('jaw') and e.bodies[b]['hand'] == h and n*e.bodies[b]['axis'][0] < 0:       # inwards: a ring around closed jaws is not gripped
                side[a, e.bodies[b]['axis'][0] > 0] = side.get((a, e.bodies[b]['axis'][0] > 0), 0.)+f
        for a in {a for (a, _), f in side.items() if f > FORCE}:
            stack, more = {a}, [a]
            while more:
                c = more.pop()
                for pair, f in press.items():
                    if c in pair and f > FORCE:
                        new = set(pair)-stack
                        stack |= new; more += new
            if all(any(side.get((c, way), 0.) > FORCE for c in stack) for way in (False, True)):
                out.update({c: h for c in stack if (c, False) in side or (c, True) in side})
    return out


def surface(e, i, n=6000):
    """Points spread evenly over a body's surface, and its corners, in its own frame."""
    z = np.load(e.path)
    t = z['pos'][z['body'] == i].reshape(-1, 3, 3).astype(float)
    a = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    k = np.searchsorted(np.cumsum(a), (np.arange(n)+.5)/n*a.sum()).clip(max=len(t)-1)
    u, v = rng.random((2, n, 1))
    u, v = np.where(u+v > 1, 1-u, u), np.where(u+v > 1, 1-v, v)
    return np.concatenate([t[k, 0]+u*(t[k, 1]-t[k, 0])+v*(t[k, 2]-t[k, 0]), e.vertices(i)])
