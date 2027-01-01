"""Give a sim's recorded path to one or two Franka arms: find where the arm can stand, slow the path where its joints
need more time, replay it in the engine and check the sim's success rule.

    python -m tools.retarget apple_plate drawer ... [--out PATH_DIR] [--film OUT_DIR] [--tries 2] [--cut]

For hands=2 the path is right then left. Both arms start at the first pair of poses. Search for opposing
pedestals and slow both paths by the same factor. The first scene view is the outside camera.

For one hand, if the arm finds no place for the whole path, or fails from all it tries, it gets only the part that does something: from .5 s before the hand first touches
a thing that can move until it is clear again after the last touch (--cut: only this). Then the way from where training episodes begin, above the
work, to the start of that part is played too, and the rule has to hold after it.

It must also reach the place above the work where training episodes begin, with 5 cm to spare (not for sims that start with a thing in the hand).
Of the places found, those come first from which it can also follow the path after coming from there (`lags`): half of the sims that failed as text actions with
"the arm does not get there" had a joint at its end by then.

A path that passes the rule but does not hold what the recorded hand holds (tools/grips.py: a chair dragged along by one finger) counts only if neither closing further nor
another place holds it. If the palm meets the thing before the pads do, no closing helps: the scene needs `back` (`tips`).

Writes the fitted path, stand and outside camera (tools/view.py) to sims/NAME/NAME.npz, then adds the tool calls if they solve it.
`tools.run --arm` plays it.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')        # many threads only wait for each other here: twice as fast with one
import numpy as np

import models
from engine.compile import load, load_model, quat_mat
from engine import patient
from engine.limits import SOLVE_LIMIT, SOLVE_RECOVERED, SOLVE_WARNINGS
from engine.franka import FLIP, GAP, HIGH, LOW, REST, SPEED, Arm, base_pose, follow, gap, links, matrix, places, poses, rank, reaches
from tools.calls import make, save
from tools.run import Replay, demo, judge, over, path as line, play, seen_from, waits
from engine.soft import tops
from tools.grips import compare, ways as held
from tools.view import keep, sides, view

CELL = .008
SHARES = Path(__file__).resolve().parents[1]/'sims'


class Furniture:
    """Which cells of a grid lie inside the fixed scenery: signed crossings of the surfaces, summed upwards."""

    def __init__(self, tri, middle, half=(1.3, 1.3, 1.5), parts=None):
        self.lo = np.asarray(middle)-half
        self.n = np.ceil(2*np.asarray(half)/CELL).astype(int)
        grid = np.zeros((self.n[0]*self.n[1], self.n[2]+1), np.int16)
        t = (tri-self.lo)/CELL-.5+[1.7e-4, 2.9e-4, 0]     # cell units; columns never run exactly along an edge
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        first = np.clip(np.ceil(t[..., :2].min(1)), 0, self.n[:2]).astype(int)
        last = np.clip(np.floor(t[..., :2].max(1)), -1, self.n[:2]-1).astype(int)
        size = np.maximum(last-first+1, 0)
        count = size[:, 0]*size[:, 1]*(np.abs(area) > 1e-9)
        for part in np.array_split(np.flatnonzero(count), max(1, count.sum()//4000000)):
            k = np.repeat(part, count[part])
            i = np.arange(len(k))-np.repeat(np.cumsum(count[part])-count[part], count[part])
            x, y = first[k, 0]+i // size[k, 1], first[k, 1]+i % size[k, 1]
            u = ((x-a[k, 0])*(c[k, 1]-a[k, 1])-(y-a[k, 1])*(c[k, 0]-a[k, 0]))/area[k]
            v = ((b[k, 0]-a[k, 0])*(y-a[k, 1])-(b[k, 1]-a[k, 1])*(x-a[k, 0]))/area[k]
            hit = (u >= 0) & (v >= 0) & (u+v <= 1)
            z = a[k, 2]+u*(b[k, 2]-a[k, 2])+v*(c[k, 2]-a[k, 2])
            cell = np.clip(np.ceil(z), 0, self.n[2]).astype(int)
            np.add.at(grid, ((x*self.n[1]+y)[hit], cell[hit]), -np.sign(area[k]).astype(np.int16)[hit])      # entering from below: a face that looks down
        self.solid = (np.cumsum(grid, 1)[:, :-1] > 0).reshape(self.n)
        if parts is not None:
            self.wires(tri, parts)

    def wires(self, tri, part):
        """The cells miss what is thinner than they are, like the guard of a fan. So of every part under 4 mm all cells are filled that its surface runs through."""
        n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        k = part-part.min()
        volume, area = np.bincount(k, ((tri[:, 0]-self.lo)*n).sum(1)/6), np.bincount(k, np.linalg.norm(n, axis=1)/2)
        t = tri[2*np.abs(volume[k]) < .004*area[k]]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        long = np.max([np.linalg.norm(b-a, axis=1), np.linalg.norm(c-b, axis=1), np.linalg.norm(a-c, axis=1)], 0)
        t = t[(t.max(1) > self.lo).all(1) & (t.min(1) < self.lo+self.n*CELL).all(1) & (long > 0)]
        for _ in range(30):                              # halve the longest edge until all are shorter than half a cell
            e = np.linalg.norm(t-np.roll(t, -1, 1), axis=2)
            i, r = e.argmax(1), np.arange(len(t))
            big = e[r, i] > CELL/2
            self.fill(t[~big].mean(1))
            t, i, r = t[big], i[big], np.arange(big.sum())
            if not len(t):
                break
            p, q, s = t[r, i], t[r, (i+1) % 3], t[r, (i+2) % 3]
            t = np.concatenate([np.stack([p, (p+q)/2, s], 1), np.stack([(p+q)/2, q, s], 1)])

    def fill(self, p):
        i = np.floor((p-self.lo)/CELL).astype(int)
        i = i[((i >= 0) & (i < self.n)).all(1)]
        self.solid[i[:, 0], i[:, 1], i[:, 2]] = True

    def __call__(self, p):
        i = np.floor((p-self.lo)/CELL).astype(int)
        ok = ((i >= 0) & (i < self.n)).all(-1)
        i = np.where(ok[..., None], i, 0)
        return self.solid[i[..., 0], i[..., 1], i[..., 2]] & ok


def skin(model, only, n=160):
    """Points spread over the parts of a model, by name."""
    out, r = {}, np.random.default_rng(0)
    for node in load_model(models.path(model))[0]:
        if node['name'] in only:
            t = node['pos'] @ node['r'].T+node['t']
            area = np.linalg.norm(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]), axis=1)
            w = r.dirichlet((1, 1, 1), n)
            out[node['name']] = np.einsum('ij,ijk->ik', w, t[r.choice(len(t), n, p=area/area.sum())])
    return out


def begins(name, goals):
    """The place above the work where training episodes begin; None if they begin with a thing in the hand, as recorded."""
    sim, path = load(name, True)
    return None if sim.scene.get('holding') else over(path, seen_from(sim.scene, goals), more=tops(sim.scene))


def swept(z, steps=7, ways=()):
    """Triangles of everything that moves, doors and drawers at several places of their whole way: the arm's base must not stand there (engine.near_base).
    ways: poses that loose things take while they are carried or pushed, (body, pose) each: a chair that is pulled out needs room for all of it."""
    out = [np.zeros((0, 3, 3))]
    for i, x in ways:
        out.append((z['pos'][z['body'] == i].astype(float) @ quat_mat(x[3:7]).T+x[:3]).reshape(-1, 3, 3))
    for i, b in enumerate(json.loads(str(z['meta']))['bodies']):
        if b['kind'] not in ('free', 'hinge', 'slide'):
            continue
        pose = np.array(b['pose'], float)
        tri = z['pos'][z['body'] == i].astype(float).reshape(-1, 3, 3) @ quat_mat(pose[3:]).T+pose[:3]
        if b['kind'] == 'free' or 'on' in b:
            out.append(tri)
            continue
        axis = np.array(b['axis'], float)
        for q in np.linspace(*b['limits'], steps)-b['q0']:
            out.append(tri+axis*q if b['kind'] == 'slide' else (tri-b['pivot']) @ quat_mat(np.r_[axis*np.sin(q/2), np.cos(q/2)]).T+b['pivot'])
    return np.concatenate(out)


def checker(name, goals, begin, ways=()):
    z = np.load(load(name, True)[1])
    p = goals[:, 0, :3]
    fixed = z['body'] == 0
    middle = (p.min(0)+p.max(0))/2                       # under a wall cupboard the floor is further down than usual: without it no pedestal stands anywhere
    down = float(np.clip(middle[2]-z['pos'][fixed][..., 2].min(), 1.5, 2))
    inside = Furniture(z['pos'][fixed].astype(float), middle, (1.3, 1.3, down), z['part'][fixed])
    from engine.penetration import Solid                       # it uses this module
    moves = swept(z, ways=ways)
    doors = Furniture(moves, middle)
    loose = Solid(moves, 20000).points if len(moves) else np.zeros((0, 3))
    foot0 = Solid(np.concatenate([n['pos'] @ n['r'].T+n['t'] for n in load_model(models.path('franka_arm'))[0] if n['name'] == 'link0']).reshape(-1, 3, 3).astype(float))
    names = [f'link{i}' for i in range(8)]
    arm = {**skin('franka_arm', names), 'hand': skin('franka_hand', ['hand'])['hand']}
    body = np.stack([arm[k] for k in names[1:]+['hand']])
    column = skin('franka_arm', ['pedestal'], 1000)['pedestal']
    ground = importlib.import_module(f'sims.{name}.{name}').scene.get('floor', FLOOR-.15)+.15          # `floor`: its height, in a scene whose z = 0 is not the table's top

    def blocked(bases, Q):
        """Share of the path on which a link is inside something, and whether nothing but the floor is under the arm. What stands on furniture has it under half of its foot at least. A place from which the
        arm cannot go where training episodes begin, above the work, or would be inside something there, is as bad as one inside a wall."""
        bad, stand = np.zeros(len(bases)), np.zeros(len(bases), bool)
        foot = np.stack(np.meshgrid(*[np.linspace(-.1, .1, 5)]*2, -np.arange(.02, 1.4, .02), indexing='ij'), -1)
        at = base_pose(np.asarray(bases))
        if begin is not None:
            far, start = reaches(at, np.array([waits(b, begin) for b in at]))
        for k, b in enumerate(at):
            if inside(arm['link0'][arm['link0'][:, 2] > .02] @ b[:3, :3].T+b[:3, 3]).any():
                bad[k] = 1
                continue
            if doors(arm['link0'] @ b[:3, :3].T+b[:3, 3]).sum() > 1 or (foot0((loose-b[:3, 3]) @ b[:3, :3]) > .002).any():       # both ways: a mug swallowed by the foot has hardly a point of the foot in it
                bad[k] = 1
                continue
            t = b @ links(np.concatenate([Q[::4, k], start[k:k+1]]) if begin is not None else Q[::4, k])
            p = np.einsum('tlij,lnj->tlni', t[..., :3, :3], body)+t[..., None, :3, 3]
            hits = (inside(p).sum(-1) > 1).any(-1)
            hits |= (doors(p[:, :2]).sum(-1) > 1).any(-1)    # links 1 and 2 hold up what they meet, and do not feel it
            # nor does the engine keep these two out of the room: not a moment of it
            bad[k] = 1 if begin is not None and (far[k] > .002 or hits[-1]) or (inside(p[:, :2]).sum(-1) > 1).any() else hits.mean()
            below = inside(foot @ b[:3, :3].T+b[:3, 3])
            under = below.any((0, 1))
            stand[k] = not under[0]
            if under[0] and below[..., :2].any(-1).mean() < .5:       # on a table, not on the edge of a chair's back
                bad[k] = 1
                continue
            if stand[k]:                                 # the pedestal may only meet the floor
                top = np.argmax(under) if under.any() else len(under)
                bad[k] += doors(column @ b[:3, :3].T+b[:3, 3]).any()
                bad[k] += not under[top:].any() or b[2, 3]-foot[0, 0, min(top, len(under)-1), 2]*-1 > ground
        return bad, stand

    def hits(base, Q):
        """Share of these postures (n, 7) in which a link is inside something."""
        t = base_pose(np.asarray(base)) @ links(Q)
        p = np.einsum('tlij,lnj->tlni', t[..., :3, :3], body)+t[..., None, :3, 3]
        return float((inside(p).sum(-1) > 1).any(-1).mean())
    blocked.hits = hits
    return blocked


FLOOR = -.45                                             # anything higher is furniture


def firm(goals, pinch, squeeze=.008):
    """Jaw widths for fingers of another shape. The recorded widths fit the glove's pads on that object. Where they hold something
    in the original sim, the arm closes a little further (its force is limited anyway); right after, it opens a little further."""
    hold = np.convolve(pinch > 1, np.ones(31), 'same') > 0                            # gaps under 0.3 s are the same grip
    hold &= np.convolve(~hold, np.ones(31), 'same') == 0
    after = np.array([hold[max(0, i-60):i].any() for i in range(len(hold))]) & ~hold
    more = np.convolve(np.pad(after*squeeze-hold*squeeze, 6, 'edge'), np.ones(13)/13, 'valid')
    g = goals.copy()
    g[:, 0, 7] = np.clip(g[:, 0, 7]+more, 0, .08)
    return g


def ease(goals, real, width, ahead=.4, after=.8):
    """The arm's path without its pull at the moment the jaws open. A hand that is held back stands up to 2 cm behind its goal; let go, it jumps there and may knock what it just
    held. So for `ahead` seconds the goal comes to where the hand really is, stays while the jaws open, and goes back over `after` seconds. real: the hand's places when played, width: between the
    jaws; they hold something where they stay further apart than told. None if they never do."""
    hold = np.convolve(width > goals[:, 0, 7]+.002, np.ones(31), 'same') > 0
    hold &= np.convolve(~hold, np.ones(31), 'same') == 0
    ends = np.flatnonzero(hold[:-1] & ~hold[1:])
    if not len(ends):
        return None
    g, told = goals.copy(), goals[:, 0, 7]
    for end in ends:
        first = max(0, end-100)
        i = first+np.flatnonzero(told[first:end+1] < told[first:end+1].min()+.002)[-1]        # they begin to open
        w = np.interp(np.arange(len(g)), [i-100*ahead, i, end+20, end+20+100*after], [0, 1, 1, 0])
        g[:, 0, :3] += (w[:, None]*(real[i]-goals[i, 0, :3])).astype(g.dtype)
    return g


def own(name, goals, begin):
    """A DROID recording was made by a Franka: its arm stays where it stood, but level, and gets the usual hand. The jaws swapped is the second way.
    Not if it does not reach `begin` from there, above the workspace."""
    f = SHARES/name/f'{name}.npz'
    if not f.exists() or 'base' not in np.load(f):
        return []
    b = np.load(f)['base']
    base = np.array([*b[:3, 3], np.arctan2(b[1, 0], b[0, 0])])
    far = 0 if begin is None else reaches(base_pose(base), waits(base_pose(base), begin)[None])[0][0]
    return rank(goals, np.tile(base, (2, 1)), np.array([0, 1]), lambda bases, Q: (np.full(2, float(far > .002)), np.zeros(2, bool)))


def close_at_the_bottom(goals, pinch, squeeze=.008, wait=40):
    """Jaw widths and a pause for a thick thing over which the hand comes down with jaws hardly wider than it. The recorded fingers bend open around it; ours are stiff: they push it away or
    jam on it. So the arm comes with wide open jaws, closes them where the hand has gone furthest along its fingers, stands still for `wait` ticks meanwhile, and goes on as with `firm`."""
    g = firm(goals, pinch, squeeze)
    hold = np.convolve(pinch > 1, np.ones(31), 'same') > 0
    if not hold.any():
        return g
    a = int(hold.argmax())
    look = slice(max(a-30, 0), a+150)
    ahead = -np.cumsum(np.einsum('ij,ij->i', np.diff(g[look, 0, :3], axis=0, prepend=g[look, 0, :3][:1]), matrix(g[look, 0].astype(float))[:, :3, 2]))
    deep = look.start+int(ahead.argmax())
    g[max(a-100, 0):deep+1, 0, 7] = GAP
    stand = np.repeat(g[deep:deep+1], wait, 0)
    stand[:, 0, 7] = np.interp(np.arange(wait), (0, 25), (GAP, g[min(deep+15, len(g)-1), 0, 7]))
    return np.concatenate([g[:deep+1], stand, g[deep+1:]])


def tips(name, goals, span=(0, None)):
    """The Robotiq hand's fingers are longer, and reach out up to 14 mm further as they close. The Franka's own hand goes in or out by the difference,
    so that its finger tips are where the recording's were. They were where the measured width says: what the jaws are told while they hold something
    is less (that is how they squeeze), and by it the hand would push on by up to 5 mm in the moment of the grip. span: the goals' seconds in the recording.
    The scene's `back` keeps the hand back by so many m: the Franka's pads are only 21 mm high, and what longer fingers hold further up slips into the gap above them.
    Below 0 the hand goes deeper: a thing that only the lowest millimetres of the pads hold slips out when the hand is a little off (squeegee_up, ladle_in_drawer: 18 and 17 of 32, with -5 and -4 mm all 32),
    as far as there is air under the tips.
    Pairs (second of the recording, m) hold it back only for a part, straight between them: `back=((14, 0), (15.5, .008))`.
    `aside` moves it in the world the same way, for the Franka's palm is wider: `aside=((0, 0, .006, 0), (.5, 0, 0, 0))`, second, x, y, z.
    `lean=((x, y, z), (ax, ay, az), deg)` turns the whole path about a line in the world: where the wide palm meets what stands beside a round knob, the Franka holds the knob a little further round (toaster_oven_upper_knob)."""
    scene = importlib.import_module(f'sims.{name}.{name}').scene
    own = scene.get('arm')
    if not own:                                          # the glove's tips are where ours are; only `back`
        g = goals.copy()
        g[:, 0, :3] += scene.get('back', 0)*matrix(g[:, 0].astype(float))[:, :3, 2]
        return g
    def tip(model, part):
        n = next(n for n in load_model(models.path(model))[0] if n['name'] == part)
        return (n['pos'].reshape(-1, 3) @ n['r'].T+n['t'])[:, 2].min(), n['extras']['axis'][2]
    (a, slope), (b, _) = tip(own['hand'], 'jaw_left_pad'), tip('franka_hand', 'jaw_left')
    g, d = goals.copy(), np.load(SHARES/name/f'{name}.npz')
    gap = g[:, 0, 7]
    if 'measured' in d:
        gap = d['measured'][round(100*span[0]):None if span[1] is None else round(100*span[1])][:len(g)]
        gap = np.pad(gap, (0, len(g)-len(gap)), 'edge')
    back = scene.get('back', 0)
    if np.ndim(back):
        back = np.interp(span[0]+np.arange(len(g))/100, *np.transpose(back))
    g[:, 0, :3] += (a+slope*gap-b+back)[:, None]*matrix(g[:, 0].astype(float))[:, :3, 2]
    if 'aside' in scene:
        t, *away = np.transpose(scene['aside'])
        g[:, 0, :3] += np.stack([np.interp(span[0]+np.arange(len(g))/100, t, a) for a in away], 1)
    if 'lean' in scene:
        at, axis, deg = scene['lean']
        axis, m = np.asarray(axis, float)/np.linalg.norm(axis), np.eye(4)
        m[:3, :3] = quat_mat(np.r_[axis*np.sin(np.radians(deg)/2), np.cos(np.radians(deg)/2)])
        m[:3, 3] = at-m[:3, :3] @ at
        g[:, 0, :7] = poses(m @ matrix(g[:, 0].astype(float)))
    return g


def carry(goals, place, most=.8):
    """The path for the arm: jaws swapped if needed, and slower wherever a joint would exceed `most` of its speed."""
    g = goals[:, 0].astype(float)
    if place['flip']:
        g[:, :7] = poses(matrix(g) @ FLIP)
    pick, Q, _, _ = follow(g, np.array([place['base']]), [0], 2)
    rush = (np.abs(np.diff(Q[:, 0], axis=0))/(np.diff(pick)[:, None]/100)/SPEED).max(1)/most
    rush = np.interp(np.arange(len(g)), (pick[1:]+pick[:-1])/2, rush)
    rush = np.array([rush[max(0, i-10):i+11].max() for i in range(len(g))])          # slow down a little ahead
    clock = np.cumsum(np.maximum(1, np.convolve(np.pad(rush, 10, 'edge'), np.ones(21)/21, 'valid')))/100
    clock -= clock[0]
    t = np.arange(round(clock[-1]*100)+1)/100
    q = g[:, 3:7]*np.cumprod(np.r_[1, np.where((g[1:, 3:7]*g[:-1, 3:7]).sum(1) < 0, -1, 1)])[:, None]
    out = np.stack([np.interp(t, clock, c) for c in np.column_stack([g[:, :3], q, np.minimum(g[:, 7], .08)]).T], 1)
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return t, out[:, None].astype(np.float32), dict(base=place['base'], q=Q[0, 0].round(4).tolist(), pedestal=place['pedestal'])


def touching(e, k=0, fixed=False):
    """Is a hand of copy k in contact with something that can move, or, if asked, with anything?"""
    kind = [b['kind'] for b in e.bodies]
    c = e.contacts(k)
    a, b = c[:, 0].astype(int), c[:, 1].astype(int)
    return any(kind[i] == 'gripper' and kind[j] != 'gripper' and (fixed or kind[j] != 'static') for i, j in [*zip(a, b), *zip(b, a)])


def track(e, t, goals, early=None):
    """Keep the contacts at the largest hand error while they are still available."""
    robot = {i for i, b in enumerate(e.bodies) if b['kind'] in ('gripper', 'link')}
    palm = {i for i in robot if e.names[i] == 'hand'}
    worst, tick, contacts, first = 0., 0, [], ''
    def observe(i):
        nonlocal worst, tick, contacts, first
        if not first and i % 4 == 0:
            hit = next(((a, b) for a, b in e.contacts()[:, :2].astype(int) if (a in palm) != (b in palm) and not {a, b} <= robot), None)
            first = hit and f'The palm first touches {e.names[hit[hit[0] in palm]]} at {t[i]:.2f} s. '
        if early is not None and i < 20 and i % 4 == 0 and touching(e, fixed=True):
            early.append(i)
        error = np.linalg.norm(e.state()[0][0, e.hands, :3]-goals[i, :, :3], axis=1).max()
        if i == 0 or error > worst:
            worst, tick, contacts = error, i, e.contacts()

    s, n, d = play(e, goals, observe, every=1)
    reason = 'Nothing touches the arm there. It is probably out of reach or moving too fast.'
    for row in sorted(contacts, key=lambda r: -r[8]):
        a, b = map(int, row[:2])
        if row[8] > 0 and (a in robot) != (b in robot):
            a, b = (a, b) if a in robot else (b, a)
            part = 'The palm' if e.names[a] == 'hand' else e.names[a]
            reason = f'{part} presses on {e.names[b]}. Check clearance before trying a firmer grip.'
            break
    return s, n, d, f'Largest hand error {1000*worst:.1f} mm at {t[tick]:.2f} s. {reason} {first or ""}'.rstrip()


def cut(name, goals, before=.5, still=1.):
    """The part of a path that does something: from `before` seconds ahead of the first touch until just after the last, then `still` seconds at rest,
    which rules on speed need. It ends as early after the last touch as the sim's rule allows, at the latest where the recording does. A thing
    still in the hand at the end stays there. Returns goals and the seconds of the recording they come from; None if the rule holds for none, or nothing would be saved."""
    e, seen = patient(name, bake=None), []
    play(e, goals, lambda i: seen.append(i) if touching(e) else None)
    e.close()
    if not seen:
        return None
    first, ends = max(0, seen[0]-round(100*before)), [min(len(goals), seen[-1]+4+round(100*s)) for s in (.3, .6, 1, 9)]
    keeps = seen[-1] > len(goals)-30                      # it ends with the thing in the hand: only the beginning can go
    parts = [goals[first:]] if keeps else [np.concatenate([goals[first:end], np.repeat(goals[end-1:end], round(100*still), 0)]) for end in ends]
    ends = [len(goals)] if keeps else ends
    if len(parts[0]) > len(goals)-50:
        return None
    n = max(map(len, parts))
    e, clear = patient(name, len(parts), bake=None), np.zeros((n, len(parts)), bool)
    s, x, _ = play(e, np.stack([np.concatenate([p, np.repeat(p[-1:], n-len(p), 0)]) for p in parts], 1),
                   lambda i: clear.__setitem__(slice(i, i+4), [not touching(e, k) for k in range(len(parts))]))
    good = [k for k, p in enumerate(parts) if (keeps or clear[len(p)-30:len(p), k].all()) and judge(Replay(e, s[:len(p), k], x[:len(p), k], np.arange(len(p))/100))[0]]
    e.close()
    return (parts[good[0]], first/100, ends[good[0]]/100) if good else None


def enter(name, goals, arm, fast=.25, turn=1.):
    """Does the rule still hold when the arm comes from where training episodes begin, instead of standing at the start of the path? Tried at once: straight there,
    from above, from 10 cm behind the hand, and from above that. Returns the ways that work."""
    e = patient(name, 4, bake=None, arm=arm)
    begin, to = waits(base_pose(arm['base']), over(e.path, seen_from(e.sim.scene, goals), more=tops(e.sim.scene))), goals[0, 0].astype(float)
    a, b = matrix(begin), matrix(to)
    up, back = np.r_[to[:2], max(begin[2], to[2])], to[:3]+.1*b[:3, 2]                  # the fingers point along -z
    ways = []
    for via in ((), ((up, a), (up, b)), ((back, b),), ((np.r_[back[:2], up[2]], a), (np.r_[back[:2], up[2]], b), (back, b))):
        keys = [(0, begin[:3], a[:3, :3], .08)]
        for p, r in (*via, (to[:3], b)):
            t0, p0, r0, _ = keys[-1]
            angle = np.arccos(np.clip((np.trace(r0.T @ r[:3, :3])-1)/2, -1, 1))
            keys.append((t0+max(np.linalg.norm(p-p0)/fast, angle/turn, .1), p, r[:3, :3], .08))
        keys[-1] = (*keys[-1][:3], to[7])
        keys.append((keys[-1][0]+.3, *keys[-1][1:]))
        ways.append(line(keys).astype(np.float32))
    n = max(map(len, ways))
    g = np.stack([np.concatenate([np.repeat(w[:1], n-len(w), 0), w, goals]) for w in ways], 1)
    e.arm.near = np.tile(REST, (4, 1))
    s, x, _ = play(e, g)
    good = [w for k, w in enumerate(('straight', 'from above', 'from behind', 'from above and behind')) if judge(Replay(e, s[:, k], x[:, k], np.arange(len(g))/100))[0]]
    e.close()
    return good


def lags(place, goals, begin, hits):
    """Share of the path on which the hand is over 15 mm or 12 degrees behind, plus the share on which a link is inside the furniture (`hits`), when an episode's arm follows it: from its posture at rest (joints REST) to the place
    above the work, straight to the path's start and along it. Over the path alone (franka.follow) the arm has the posture that suits the path best; an episode has
    not, and with the wrist wound up the wrong way a joint comes to its end. A joint with less than 2 degrees left
    counts .001. Kinematics only, 1 s."""
    _, h, stand = carry(goals, place)
    base, to = np.array(stand['base']), h[0, 0].astype(float)
    start = waits(base_pose(base), begin)
    n = round(100*max(np.linalg.norm(to[:3]-start[:3])/.25, 1.5))
    u, sign = np.linspace(0, 1, n)[:, None], np.sign(start[3:7] @ to[3:7]) or 1
    way = (1-u)*start+u*np.r_[to[:3], sign*to[3:7], to[7]]
    way[:, 3:7] /= np.linalg.norm(way[:, 3:7], axis=1, keepdims=True)
    way = np.concatenate([way[:, None], h])
    arm, behind, Q = Arm(1, base), [], []
    arm.start(way[:1])
    for g in way[:, None]:
        have = arm.move(g)[0][0, 0].astype(float)
        dp, dr = gap(matrix(have), matrix(g[0, 0].astype(float)))
        behind.append(np.linalg.norm(dp) > .015 or np.linalg.norm(dr) > np.radians(12))
        Q.append(arm.q[0].copy())
    room = np.minimum(np.array(Q)-LOW, HIGH-np.array(Q)).min()
    return float(np.mean(behind))+hits(base, np.array(Q[::4]))+.001*(room < np.radians(2))


def attempt(name, g, tries, whole, span=(0, None)):
    """Give one path to the arm. Returns None if there is no place for it, 'early' if a cut path starts too late, or (passed, t, goals, arm, jaws adapted) of the best try."""
    # With no editable demo the saved path already targets the Franka fingers.
    f = tips(name, g, span) if hasattr(importlib.import_module(f'sims.{name}.{name}'), 'demo') else g.copy()
    begin = begins(name, f)
    e = patient(name, bake=None)
    states, _, notes = play(e, g)
    pinch, ways = notes[:, 0, 2], []
    for i, b in enumerate(e.bodies):
        if b['kind'] == 'free':
            last = states[0, 0, i, :3]
            for x in states[::10, 0, i, :7]:
                if np.linalg.norm(x[:3]-last) > .05:
                    ways, last = [*ways, (i, x.astype(float))], x[:3]
    e.close()
    blocked = checker(name, f, begin, ways)
    every = own(name, f[:, 0], begin)+places(f[:, 0], blocked)
    found = [p for p in every if p['share'] > .88 and p['inside'] < .02]          # where the arm falls behind, the replay decides
    if not found:
        print(f'NO PLACE {name}{"" if whole else " (cut)"}: {every[0]}', flush=True)
        return None
    if begin is not None:                                # those first that an episode's arm can follow too, from above the work
        late = [lags(p, f, begin, blocked.hits) for p in found[:12]]
        order = sorted(range(len(late)), key=lambda i: late[i])
        print(f'  {name}: coming from above, {late[order[0]]:.1%} of the path is out of reach or blocked by furniture', flush=True)
        found = [found[i] for i in order]+found[12:]
    best, rows = None, [(p, w, how) for p in found[:tries] for w, how in (((f, ''), (firm(f, pinch), ' firm'), (close_at_the_bottom(f, pinch), ' closing late')) if (pinch > 1).any() else ((f, ''),))]
    for i, (p, w, how, eased) in enumerate([(*x, False) for x in rows]+[(*x, True) for x in rows]):          # eased: only if nothing else works
        if eased and best[0][0]:
            break
        t, h, arm = carry(w, p)
        if eased:
            e = patient(name, bake=None, arm=arm)
            s = play(e, h)[0]
            jaw = next(k for k, b in enumerate(e.bodies) if b['name'].startswith('jaw'))
            h = ease(h, s[:, 0, e.hands[0], :3], s[:, 0, jaw, 13])
            e.close()
            if h is None:
                break
        e = patient(name, bake=None, arm=arm)
        early = []
        s, n, d, report = track(e, t, h, early if not whole and begin is not None else None)
        ok, c = judge(Replay(e, s[:, 0], n[:, 0], t))
        off, deep = 1e3*np.linalg.norm(s[:, 0, e.hands[0], :3]-h[:, 0, :3], axis=1), max(0, -1e3*d[:, 0, 0].min())
        e.close()
        way = ''
        if ok and early:
            print(f'  {name} try {i}: this hand touches something at once, it has to begin earlier', report, sep='\n', flush=True)
            return 'early'
        if ok and not whole and begin is not None:
            into = enter(name, h, arm)
            ok, way = bool(into), f', from above the work: {" + ".join(into) or "fails"}'
        luck = False
        if ok:                                           # the rule also passes for a chair that one finger drags along: then the firm grip or another place may hold it
            worst, told, _ = compare(name, held([name], True, [(t, h, arm)])[0])
            luck, way = worst > 1, f'{way}, {told}'
        print(f'  {name} try {i}{how}{" eased" if eased else ""}: {"PASS" if ok else "FAIL"} {json.dumps(c)} slower x{len(h)/len(g):.2f}, hand off by {np.median(off):.1f} mm, at worst {off.max():.1f}, overlap {deep:.2f} mm{way}; {p}', flush=True)
        if not ok:
            print(report, flush=True)
        rate = ok, deep <= 1, not luck, -deep if ok else 0          # one that cuts into things, or does not hold what the recorded hand holds, only if no other place works
        if best is None or rate > best[0]:
            best = rate, (ok, t, h, arm, w is not f), f'try {i}, on the path {p["share"]:.0%}', deep
        if ok and deep <= 1 and not luck:
            break
    (ok, _, h, _, tight), told, deep = best[1:]
    print(f'{"PASS" if ok else "FAIL"} {name}{"" if whole else " (cut)"}: {len(found)} places, {told}{", jaws adapted" if tight else ""}, slower x{len(h)/len(g):.2f}'
          f'{f", OVERLAP {deep:.2f} mm: see tools.run --arm" if ok and deep > 1 else ""}', flush=True)
    return best[1]


def paired(name, goals, tries):
    """Choose opposite pedestal sites and keep the two paths on a common clock."""
    scene = importlib.import_module(f'sims.{name}.{name}').scene
    centre = np.median(goals[:, :, :2], axis=(0, 1))
    options = []
    for i, sign in enumerate((1, -1)):
        hand = goals[:, i:i+1]
        bases = np.array([[*(centre+[sign*r, y]), z, np.arctan2(-y, -sign*r)]
                          for r in (.58, .63, .68, .73) for y in (0, -.18, .18, -.32, .32)
                          for z in (-.12, 0, .12, .24)])
        found = rank(hand[:, 0], bases, np.zeros(len(bases)), checker(name, hand, None))
        options.append([p for p in found if p['pedestal'] and not p['inside'] and p['worst_mm'] < 2 and p['worst_deg'] < 1])
        if not options[-1]:
            raise ValueError(f'No pedestal for hand {i}: {found[0]}')
    pairs = sorted(((i+j, a, b) for i, a in enumerate(options[0][:tries]) for j, b in enumerate(options[1][:tries])), key=lambda x: x[0])
    for _, a, b in pairs[:tries]:
        arms = [dict(base=p['base'], q=p['start'], pedestal=True) for p in (a, b)]
        arm = dict(arms=arms, view=scene['views'][0])
        scale = max(1., a['slow_down']/.8, b['slow_down']/.8)
        t = np.arange(round((len(goals)-1)*scale)+1)/100
        h = np.empty((len(t), 2, 8), np.float32)
        for i in range(2):
            g = goals[:, i].copy()
            g[:, 3:7] *= np.cumprod(np.r_[1, np.where((g[1:, 3:7]*g[:-1, 3:7]).sum(1) < 0, -1, 1)])[:, None]
            h[:, i] = np.stack([np.interp(t, np.arange(len(g))*scale/100, c) for c in g.T], 1)
        h[..., 3:7] /= np.linalg.norm(h[..., 3:7], axis=-1, keepdims=True)
        h[..., 7] = np.minimum(h[..., 7], GAP)
        yield t, h, arm


def repeat_pair(name, goals, tries):
    for t, h, arm in paired(name, goals, tries):
        e = patient(name, bake=None, arm=arm)
        try:
            s, n, d, report = track(e, t, h)
            ok, checks = judge(Replay(e, s[:, 0], n[:, 0], t))
            flags = d[..., 6].astype(int)
            overflow = np.bitwise_or.reduce(flags, axis=None) & ~SOLVE_WARNINGS
            print(name, checks, 'overlap mm', -1000*d[..., 0].min(), 'overflow', overflow, 'Newton limit warnings', np.count_nonzero(flags & SOLVE_LIMIT),
                  'recovered ticks', np.count_nonzero(flags & SOLVE_RECOVERED), flush=True)
            if ok and not overflow and d[..., 0].min() > -.001:
                from tools.jaw_overlap import MOST, sunk
                if not any(depth > MOST for depth, *_ in sunk(e, s[:, 0], t)):
                    return True, t, h, arm, False
            print(report, flush=True)
        finally:
            e.close()


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('--film'); a.add_argument('--tries', type=int, default=2); a.add_argument('--cut', action='store_true')
    a.add_argument('--out', type=Path, help='save Franka paths here instead of replacing the originals')
    a = a.parse_args(argv)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
    good = 0
    for name in a.sims:
        try:
            print(f'{name}: fitting the arm, minutes for a short motion, up to an hour with cloth or paper', flush=True)
            _, g = demo(name)
            if g.shape[1] == 2:
                best, part = repeat_pair(name, g, a.tries), None
            else:
                best, part = None if a.cut else attempt(name, g, a.tries, True), None
            if g.shape[1] == 1 and not (best and best[0]):
                for before in (.5, 1, 2):
                    part = cut(name, g, before)
                    if not part:
                        print(f'  {name}: nothing to cut, or the rule does not hold for the part alone', flush=True)
                        break
                    print(f'  {name}: cut to {part[1]:.1f} .. {part[2]:.1f} of {len(g)/100:.1f} s', flush=True)
                    again = attempt(name, part[0], a.tries, False, part[1:])
                    if again != 'early':
                        best = again or best
                        break
            if not best:
                continue
            ok, t, h, arm, tight = best
            if ok:
                source = SHARES/name/f'{name}.npz'
                extra = {}
                if source.exists():
                    with np.load(source) as saved:
                        extra = {k: saved[k] for k in saved if k not in ('t', 'goals', 'arm', 'calls')}
                folder = a.out or source.parent
                file = folder/source.name
                np.savez_compressed(file, t=t, goals=h, arm=json.dumps(arm), **extra)
                if g.shape[1] == 1:
                    print(f'  {name}: choosing the outside camera', flush=True)
                    e = patient(name, bake=None, arm=arm)
                    s, n, _ = play(e, h)
                    e.close()
                    place, told = view(name, e, np.load(file), s[:, 0], n[:, 0]).find(sides(e.sim.scene))
                    keep(name, place, folder)
                    print(f'  {name}: the outside camera shows {told}', flush=True)
                try:
                    calls = make(name, h, arm, movie=a.film)
                except Exception as exc:
                    why = ' '.join(str(exc).splitlines()) or type(exc).__name__
                    print(f'{name}: path saved, tool calls failed ({why}). Repair the motion or try python -m tools.calls {name} --mm X', flush=True)
                    continue
                save(file, calls)
                good += 1
        except Exception as x:
            print(f'ERROR {name}: {x!r}', flush=True)
    print(f'{good}/{len(a.sims)} repeated by the arm')
    return good == len(a.sims)


if __name__ == '__main__':
    sys.exit(not main())
