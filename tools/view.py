"""Where the outside camera of a Franka sim stands: one place per sim, whatever the start of the episode.

    python -m tools.view NAME...            look for the place again and keep it in sims/NAME/NAME.npz, as tools.retarget does for a new sim
    python -m tools.view NAME... --check    how much is seen from the present place
    python -m tools.view NAME... --exact    look for the place with the exact picture (some minutes): for small things in a bowl that moves too. The quick search does not
                                           let moved things hide each other
    python -m tools.view A B --shared       the same, one place for both: the two halves of a pair, whose pictures must be the same

The outside camera faces the arm from beyond the work, 0.87 m out and 0.70 m up, 45 degrees wide. The work is anywhere and has
furniture around it. It looks at the work, and steps aside, up or back only as far as it takes to see
    the thing to be moved, from the start    the place where it goes    the waiting hand
    fixed places that the text names, given as points in the scene's `marks={'mark': [[x, y, z], ...]}` (a scribble on a wall that is to be wiped)
`share` is the part of a thing's pixels that nothing hides and that lie in the picture, not in its outer tenth. Of a door or drawer much is always hidden:
it counts against the best place there is.
"""
import json
import re

import numpy as np

from engine.compile import quat_mat
from engine import patient
from engine.franka import base_pose, links, poses, reaches
from tools.run import SIMS, over, play, seen_from, waits
from engine.soft import tops

HALF, EDGE = np.tan(np.radians(22.5)), .9                # half the picture at a distance of one; what counts as not at the edge
PIXELS = 96                                              # of the depth picture, which sees HALF
TURN = .003                                              # what a degree aside costs, in shares
PLACES = (.70, .87), (.85, .95), (.95, .75), (.55, .98), (.56, .70)      # up and out; the usual one first, the last one nearer, for small things
SIDES = 0, 15, -15, 30, -30, 45, -45, 60, -60, 80, -80, 100, -100, 125, -125, 150, -150, 165, -165       # beyond 125 for tall doors that open towards the arm


def facing(points, eye):
    """How flat a mark is looked at: 1 up to 60 degrees from straight on, then less, 0 along its wall. A straight line has no face: 1."""
    p = np.asarray(points, float)
    c = p.mean(0)
    size, axes = np.linalg.svd(p-c, full_matrices=False)[1:]
    if len(p) < 3 or size[1] < .1*size[0]:
        return 1.
    return min(1., 2*abs(axes[2] @ (eye-c))/np.linalg.norm(eye-c))


def scatter(tri, step, rng):
    """Points on triangles, about one per step x step."""
    n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = np.linalg.norm(n, axis=1)/2
    k = np.repeat(np.arange(len(tri)), rng.poisson(np.minimum(area/step**2, 4e5)))
    a, b = rng.random((2, len(k), 1))
    a, b = np.where(a+b > 1, 1-a, a), np.where(a+b > 1, 1-b, b)
    return np.concatenate([tri[:, 0], tri[k, 0]+a*(tri[k, 1]-tri[k, 0])+b*(tri[k, 2]-tri[k, 0])])


def moved_things(bodies, s0, s1):
    """What a demonstration moves, as (body, kind); (None, 'cable') if it is only a cable."""
    free = [(i, 'free') for i, b in enumerate(bodies) if b['kind'] == 'free' and np.linalg.norm(s1[i, :3]-s0[i, :3]) > .03]
    joints = [(i, 'joint') for i, b in enumerate(bodies) if b['kind'] in ('hinge', 'slide') and abs(s1[i, 13]-s0[i, 13]) > (.15 if b['kind'] == 'hinge' else .02)]
    return sorted(free+joints)


class View:
    def __init__(self, path, goals, base, wait, s0, s1, x0=None, x1=None, scene=None, things={}):
        """path: a compiled sim; wait: the hand's pose at the start; s0, s1, x0, x1: bodies and cable where the demonstration begins and ends.
        scene: points defining a recorded work area. things: triangles by name for the loose objects in it."""
        z, rng = np.load(path), np.random.default_rng(0)
        meta = json.loads(str(z['meta']))
        bodies = meta['bodies']
        self.base, self.wait = base, wait[:3]
        moved = [] if scene is not None else moved_things(bodies, s0, s1) or ([(None, 'cable')] if x0 is not None and len(x0) else [])
        parts = [z['pos'][z['body'] == i].astype(float) for i in range(len(bodies))]
        at = lambda p, pose: p @ quat_mat(np.asarray(pose[3:7], float)/np.linalg.norm(pose[3:7])).T+pose[:3]
        # what is seen: at its start, and where it goes
        self.start, self.end = [], []
        for i, kind in moved:
            for out, s, x in ((self.start, s0, x0), (self.end, s1, x1)):
                out.append(at(scatter(parts[i], .004, np.random.default_rng(i)), s[i]) if i is not None else np.repeat(x, 4, 0)+rng.normal(0, .001, (4*len(x), 3)))
        self.kinds = [kind for _, kind in moved]
        path_ = goals[:, 0, :3].astype(float)
        if scene is not None:                            # small balls in place of the things
            ball = np.concatenate([np.asarray(scene, float)+rng.normal(0, .006, 3) for _ in range(40)])
            self.start = [scatter(np.asarray(t, float), .004, np.random.default_rng(i)) for i, t in enumerate(things.values())] or [ball]
            self.end, self.kinds = [ball], ['free']*len(self.start)
            moved = [(i, 'free') for i, b in enumerate(bodies) if b['name'] in things]           # do not hide themselves
            s0 = [b['pose'] for b in bodies]
        elif not moved:                                  # it ends as it began, a door opened and shut: the hand's way must do
            self.start, self.end, self.kinds = [path_], [path_], ['joint']
        marks = [np.asarray(m, float) for m in meta.get('marks', {}).values()]
        self.work = np.mean([(p.min(0)+p.max(0))/2 for p in self.start+self.end+marks], 0)
        if set(self.kinds) == {'joint'}:                 # a door is large: look at the side where the hand works on it
            gap = np.array([np.linalg.norm(np.concatenate(self.start+self.end)[::7]-p, axis=1).min() for p in path_[::10]])
            near = path_[::10][gap < gap.min()+.05]
            self.work = (self.work+(near.min(0)+near.max(0))/2)/2
        self.marks = marks
        self.end += [np.repeat(m, 9, 0)+rng.normal(0, .002, (9*len(m), 3)) for m in marks]          # to be seen like a goal
        self.kinds += ['free']*len(marks)
        # what hides it: the scenery, all other things, and the waiting arm
        q = reaches(base, wait[None])[1]
        joint = base @ links(q)[0]
        poses_ = {'link0': poses(base), 'hand': wait, 'jaw_left': wait, 'jaw_right': wait, **{f'link{i}': poses(joint[i-1]) for i in range(1, 8)}}
        rest, arm = [], []
        self.hand = np.concatenate([at(scatter(parts[i], .006, rng), wait) for i, b in enumerate(bodies) if b['kind'] == 'gripper'])
        for i, b in enumerate(bodies):
            if b['name'] == 'pedestal' or i in [i for i, _ in moved]:
                continue
            pose = poses_[b['name']] if b['kind'] in ('gripper', 'link') else s0[i] if i else [0, 0, 0, 0, 0, 0, 1.]
            tri = at(parts[i].reshape(-1, 3), pose).reshape(-1, 3, 3)
            tri = tri[np.linalg.norm(np.clip(self.work, tri.min(1), tri.max(1))-self.work, axis=1) < 1.5]
            p = scatter(tri, .006, rng)
            (arm if b['kind'] in ('gripper', 'link') else rest).append(p[np.linalg.norm(p-self.work, axis=1) < 1.5])
        self.rest, self.fixed = np.concatenate(rest+arm), np.concatenate(rest)
        leaf = [p for p, kind in zip(self.start, self.kinds) if kind == 'joint'] if scene is None and moved else []
        self.leaf = np.concatenate(leaf) if leaf else np.zeros((0, 3))         # the door itself hides the hand: a tall one was looked at from behind (shower_door_open)

    def depth(self, eye, target, points, size=PIXELS, wide=1):
        """Pixel and distance of points; a picture `wide` times as large around the same middle."""
        ahead = (target-eye)/np.linalg.norm(target-eye)
        right = np.cross(ahead, [0, 0, 1]); right /= np.linalg.norm(right)
        d = (points-eye) @ np.column_stack([right, np.cross(ahead, right), ahead])
        good = d[:, 2] > .05
        uv = np.floor((d[:, :2]/np.maximum(d[:, 2:], .05)/HALF+wide)*size/2).astype(int)
        good &= ((uv >= 0) & (uv < wide*size)).all(1)
        return (uv[:, 1]*wide*size+uv[:, 0])[good], d[good, 2]

    def barred(self, eye, target):
        """Share of the picture in front of which something stands close to the camera, a post or a window frame; 5 if it is right at the lens."""
        d = self.fixed-eye
        ahead = d @ (target-eye)/np.linalg.norm(target-eye)
        if ((ahead > 0) & (ahead < .15) & ((d**2).sum(1)-ahead**2 < (1.5*HALF*ahead+.01)**2)).any():      # a wall 2 cm before the lens: `depth` and `share` do not see it
            return 5
        pixel, far = self.depth(eye, target, self.fixed)
        return len(np.unique(pixel[far < .6*np.linalg.norm(target-eye)]))/PIXELS**2

    def share(self, eye, target):
        """Pixels seen, all that there would be with nothing in the way, and those of them in the picture, for: things at the start, their goals, the hand."""
        W, out = 3, []
        size = W*PIXELS
        rest = np.full(size*size, 9.)
        np.minimum.at(rest, *self.depth(eye, target, self.rest, wide=W))
        before = rest.copy()                             # what hides the hand
        np.minimum.at(before, *self.depth(eye, target, self.leaf, wide=W))
        before = before.reshape(size, size)
        rest = rest.reshape(size, size)
        thick = np.minimum.reduce([np.roll(rest, k, (0, 1)) for k in ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0))])      # no holes between the points; pixels are 9 mm
        inner = np.abs(np.arange(size)+.5-size/2) < EDGE*PIXELS/2
        crowd = np.full(size*size, 9.)                   # loose objects can hide each other
        if len(self.start) > len(self.end):
            for p in self.start:
                np.minimum.at(crowd, *self.depth(eye, target, p, wide=W))
        crowd = crowd.reshape(size, size)
        for groups in (self.start, self.end, [self.hand]):
            row = []
            for p in groups:
                own = np.full(size*size, 9.)
                np.minimum.at(own, *self.depth(eye, target, p, wide=W))
                own = own.reshape(size, size)
                there = own < 9
                free = own < (before if groups[0] is self.hand else np.minimum(thick, crowd) if groups is self.start else thick)+.012
                inside = there & inner & inner[:, None]
                row.append(((inside & free).sum(), there.sum(), inside.sum()))
            if groups is self.end:
                n = len(row)-len(self.marks)
                row[n:] = [(round(a*facing(m, eye)), b, c) for (a, b, c), m in zip(row[n:], self.marks)]
            out.append(row)
        return out

    def find(self, right=lambda way: True):
        """The best place, dict(eye, target), and what it shows. right: may this direction be the right side of the picture?"""
        return self.ranked(right)[0]

    def ranked(self, right=lambda way: True, angles=None):
        """All places like that, the best first. angles: only from these sides of the work, in the world."""
        out, tries = np.arctan2(*(self.work[:2]-self.base[:2, 3])[::-1]), []
        for k, (up, far) in enumerate(PLACES):
            for side in SIDES if angles is None else np.degrees(np.array(angles)-out):
                a = out+np.radians(side)
                if not right(np.array([-np.sin(a), np.cos(a)])):
                    continue
                for part in (0, .25, .5):                # how far it looks from the work towards the hand
                    target = self.work+part*(self.wait-self.work)
                    eye = target+[far*np.cos(a), far*np.sin(a), up]
                    tries.append((1.5*self.barred(eye, target)+TURN*abs(side)*(angles is None)+(0, .04, .06, .06, .06)[k]+.02*(.5-part), eye, target, self.share(eye, target)))
        self.most = [[max(t[3][w][j][0]*((t[2]-t[1])**2).sum() for t in tries) for j in range(len(g))] for w, g in enumerate((self.start, self.end))]
        rows = []                                        # the last term: a goal hidden in a cupboard, then at least the cupboard
        for cost, eye, target, seen in tries:
            r = self.sums(eye, target, seen)
            rows.append((cost+1.5*max(0, .85-r['start'])+1.5*max(0, .8-r['goal'])+.4*max(0, .9-r['hand'])+.8*max(0, .6-r['hand'])+.3*max(0, 1-r['pixels']/80)
                         +.6*max(0, .8-min(k/max(1, m) for _, m, k in seen[1])), eye, target, r))
        out = []
        for _, eye, target, r in sorted(rows, key=lambda r: r[0]):
            told = {k: round(float(v), 2) for k, v in r.items()}
            out.append((dict(eye=eye.round(4).tolist(), target=target.round(4).tolist(), seen=told), told))
        return out

    def sums(self, eye, target, seen=None):
        seen, near = seen or self.share(eye, target), ((target-eye)**2).sum()      # a door looks larger from near by, that does not count
        start, goal = [min(n*near/self.most[w][j] if self.kinds[j] == 'joint' and self.most[w][j] else n/max(1, m) for j, (n, m, _) in enumerate(seen[w])) for w in (0, 1)]
        return dict(start=start, goal=goal, hand=seen[2][0][0]/max(1, seen[2][0][1]), pixels=min(n for n, _, _ in seen[0])*(256/PIXELS)**2)


class Picture:
    """What the outside camera shows, exactly: which body every pixel sees, and how far away, by rays through all triangles where they stand. On the CPU, some seconds.
    `View` guesses that for hundreds of places from points; this is the judge of one place. Cables are left out."""

    def __init__(self, path):
        z = np.load(path)
        meta = json.loads(str(z['meta']))
        self.pos, self.body, self.bodies, self.fixed = z['pos'].astype(float), z['body'], meta['bodies'], meta.get('marks', {})

    def rays(self, state, place, who=None, wide=1, size=PIXELS):
        """state: (bodies, 7+). Body number (-1: nothing) and distance ahead of each pixel. who: only these bodies; wide: a picture so many times larger around the same middle."""
        eye, target = (np.asarray(place[k], float) for k in ('eye', 'target'))
        f = (target-eye)/np.linalg.norm(target-eye)
        x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x)
        turn = np.stack([x, np.cross(f, x), f], 1)       # right, down, ahead
        n, edge = wide*size, wide*HALF
        u = (np.arange(n)+.5)/n*2*edge-edge
        d = np.stack([np.tile(u, n), np.repeat(u, n), np.ones(n*n)], 1)
        near, body = np.full(n*n, np.inf), np.full(n*n, -1)
        for i in range(len(self.bodies)) if who is None else who:
            q = np.asarray(state[i], float)
            t = ((self.pos[self.body == i].reshape(-1, 3) @ quat_mat(q[3:7]/np.linalg.norm(q[3:7])).T+q[:3]-eye) @ turn).reshape(-1, 3, 3)
            out = (t[..., 2] <= 0).all(1)
            for k in (0, 1):
                out |= (t[..., k] > edge*t[..., 2]).all(1) | (-t[..., k] > edge*t[..., 2]).all(1)
            t = t[~out]
            if not len(t):
                continue
            safe = t[..., 2] > 1e-3                      # else it reaches behind the lens: all pixels
            uv = np.where(safe[..., None], (t[..., :2]/np.maximum(t[..., 2:], 1e-3)/edge+1)*n/2, 0)
            lo = np.where(safe.all(1)[:, None], np.clip(np.floor(uv.min(1)), 0, n-1), 0).astype(int)
            hi = np.where(safe.all(1)[:, None], np.clip(np.floor(uv.max(1)), 0, n-1), n-1).astype(int)+1
            size_ = hi-lo
            count = size_.prod(1)
            for part in np.split(np.arange(len(t)), np.flatnonzero(np.diff(np.cumsum(count)//2000000))+1):
                k = np.repeat(part, count[part])
                j = np.arange(len(k))-np.repeat(np.cumsum(count[part])-count[part], count[part])          # the j-th pixel of the box around triangle k
                r = (lo[k, 1]+j//size_[k, 0])*n+lo[k, 0]+j % size_[k, 0]
                a, b, c = t[k, 0], t[k, 1], t[k, 2]
                side = np.stack([(np.cross(*e)*d[r]).sum(1) for e in ((a, b), (b, c), (c, a))])          # on which side of every edge the ray passes
                hit = (side >= 0).all(0) | (side <= 0).all(0)
                a, r = a[hit], r[hit]
                m = np.cross(b[hit]-a, c[hit]-a)
                with np.errstate(divide='ignore', invalid='ignore'):
                    far = (a*m).sum(1)/(m*d[r]).sum(1)
                good = far > 1e-4
                r, far = r[good], far[good]
                new = np.full(n*n, np.inf)
                np.minimum.at(new, r, far)
                body[new < near] = i
                near = np.minimum(near, new)
        return body.reshape(n, n), near.reshape(n, n)

    def seen(self, state, place, groups):
        """For each group of bodies (visible share, visible pixels of 256 x 256). Share of all pixels it would have alone, in or beside the picture."""
        body, _ = self.rays(state, place)
        out = []
        for g in groups:
            mine, alone = np.isin(body, g).sum(), (self.rays(state, place, g, wide=3)[0] >= 0).sum()
            out.append((mine/max(1, alone), mine*(256/PIXELS)**2))
        return out

    def marks(self, state, place, size=256):
        """{name: (share of its points that are in the picture, not at its edge and not hidden, less if it is looked at along the wall (`facing`), pixels of 256 x 256 that they cover)} for the scene's `marks`, given more closely by points between their points."""
        out = {}
        for name, m in self.fixed.items():
            m = np.asarray(m, float)
            p = np.concatenate([m[:-1]+u*(m[1:]-m[:-1]) for u in np.linspace(0, 1, 9)]) if len(m) > 1 else m
            eye, target = (np.asarray(place[k], float) for k in ('eye', 'target'))
            f = (target-eye)/np.linalg.norm(target-eye)
            x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x)
            d = (p-eye) @ np.stack([x, np.cross(f, x), f], 1)
            uv = np.floor((d[:, :2]/np.maximum(d[:, 2:], 1e-3)/HALF+1)*size/2).astype(int)
            good = (d[:, 2] > .05) & (np.abs(uv+.5-size/2) < EDGE*size/2).all(1)
            far = self.rays(state, place, size=size)[1]
            good[good] = d[good, 2] < far[uv[good, 1], uv[good, 0]]+.02
            out[name] = float(good.mean())*facing(m, eye), float(len(np.unique(uv[good], axis=0)))
        return out

    def barred(self, state, place, near=.15):
        """Share of the picture that shows something fixed closer than this to the lens."""
        body, far = self.rays(state, place, [i for i, b in enumerate(self.bodies) if b['kind'] in ('static', 'hinge', 'slide') and b['name'] != 'pedestal'])
        return float((far < near).mean())


def lens(place):
    """For the renderer: the camera at a place, dict(eye, target)."""
    return dict(eye=np.array(place['eye']), target=np.array(place['target']), fov_px=128/HALF, width=256)


def whole(path, work, base):
    """Find a camera that shows the specified work area and its loose objects."""
    work = np.array(work, float)
    z = np.load(path)
    things = {b['name']: (z['pos'][z['body'] == i].reshape(-1, 3).astype(float) @ quat_mat(np.array(b['pose'][3:7], float)).T+b['pose'][:3]).reshape(-1, 3, 3)
              for i, b in enumerate(json.loads(str(z['meta']))['bodies']) if b['kind'] == 'free'}
    wait = waits(base, over(path, work[:, None], .15))
    return View(path, work[:, None], base, wait, None, None, scene=work, things=things).find()


def keep(name, place, folder=None):
    """Writes the place next to the arm's, with what it shows: view['seen']."""
    f = (folder or SIMS/name)/f'{name}.npz'
    z = dict(np.load(f))
    np.savez_compressed(f, **{**z, 'arm': json.dumps({**json.loads(str(z['arm'])), 'view': place})})


def sides(scene):
    """If the text says left or right, both must stay where the scene's first view shows them."""
    if not re.search(r'\b(left|right)', scene['title'], re.I):
        return lambda way: True
    first = scene['views'][0]
    x, y = np.subtract(first['target'], first['eye'])[:2]
    return lambda way: way @ [y, -x] > 0


def view(name, e, z, s, x):
    """View of a sim whose arm path z has been played in engine e: states s and cable nodes x at its beginning and end."""
    goals = z['goals']
    base = base_pose(json.loads(str(z['arm']))['base'])
    wait = goals[0, 0].astype(float) if e.sim.scene.get('holding') else waits(base, over(e.path, seen_from(e.sim.scene, goals), more=tops(e.sim.scene)))
    # A door opened and shut again ends as it began: look at it where it stands open widest, else nobody asks whether it is seen (cupboard_open_shut).
    bodies, k = json.loads(str(np.load(e.path)['meta']))['bodies'], len(s)-1
    turned = [i for i, b in enumerate(bodies) if b['kind'] in ('hinge', 'slide')]
    if turned and not moved_things(bodies, s[0], s[k]):
        k = int((abs(s[:, turned, 13]-s[0, turned, 13])/[.15 if bodies[i]['kind'] == 'hinge' else .02 for i in turned]).max(1).argmax())
    return View(e.path, goals, base, wait, s[0], s[k], x[0], x[k])


GOAL = ' at its goal'


def visible(g, pic, place, best=None):
    """What the outside camera shows at this start, {what: (share, pixels, how large it looks)}, counted in the picture itself: each thing to be moved, the same where the
    demonstration leaves it and the hand. Of a door or drawer much is always hidden: it is compared with the best place."""
    now, moved, kind = g.states[0][-1], [i for i, _ in g.moved if i is not None], dict(g.moved)
    end = now.copy()
    end[moved] = g.s1[moved]
    called = [i for i, b in enumerate(g.e.bodies) if b['name'] in g.scene.get('called', ()) and i not in moved]
    out, near, name = {}, float(np.sum(np.subtract(place['target'], place['eye'])**2)), lambda i: g.e.bodies[i]['name']
    for state, which, more in ((now, moved+called, ''), (end, moved, GOAL)):
        for i, (share, pixels) in zip(which, pic.seen(state, place, [[i] for i in which])):
            if kind.get(i) == 'joint' and best:
                share = min(1, pixels*near/max(1, best[name(i)+more][2]))
            out[name(i)+more] = share, pixels, pixels*near
    out.update({k: (share, pixels, pixels*near) for k, (share, pixels) in pic.marks(now, place).items()})
    share, pixels = pic.seen(now, place, [g.e.hands])[0]
    return {**out, 'hand': (share, pixels, pixels*near)}


def _prepare(*args):
    _judged.at = args


def _judged(k):
    pic, v, g, tries = _judged.at
    side, high, eye, target = tries[k]
    place = dict(eye=eye.round(4).tolist(), target=target.round(4).tolist())
    barred = v.barred(eye, target)
    if barred >= 5:
        return np.inf, place
    seen = {n: float(s[0]) for n, s in visible(g, pic, place).items()}
    goal = [s for n, s in seen.items() if n.endswith(' at its goal')]
    hand, start = seen['hand'], min(s for n, s in seen.items() if n != 'hand' and not n.endswith(' at its goal'))
    cost = 1.5*barred+TURN*abs(side)+high+1.5*max(0, .85-start)+1.5*max(0, .8-min(goal, default=1.))+.4*max(0, .9-hand)+.8*max(0, .6-hand)
    return cost, {**place, 'seen': dict(start=round(start, 2), goal=round(min(goal, default=1.), 2), hand=round(hand, 2))}


def exact(name, workers=4):
    """The best place by `Picture`, with the costs of `View.find`: dict(eye, target, seen). For loose things only, not for doors."""
    best = min(judged(name, workers)[0], key=lambda r: r[0])
    if not np.isfinite(best[0]):
        raise ValueError('something stands before the lens at every place')
    return best[1]


def shared(names, workers=4):
    """One place for sims that are to have the same picture (the two halves of a pair): the best by the dearest of them."""
    rows, work = judged(names[0], workers)
    rows = [rows]+[judged(n, workers, work)[0] for n in names[1:]]
    cost, k = min((max(r[k][0] for r in rows), k) for k in range(len(rows[0])))
    if not np.isfinite(cost):
        raise ValueError('something stands before the lens at every place')
    return [dict(r[k][1], eye=rows[0][k][1]['eye'], target=rows[0][k][1]['target']) for r in rows]


def judged(name, workers=4, work=None):
    """[(cost, place)] of all places tried around the middle of the work (or around `work`), and that middle."""
    import types
    from concurrent.futures import ProcessPoolExecutor

    from engine.batch import Group
    g = Group(name, 1, arm=True)
    g.reset()
    s, x, _ = play(g.e, g.goals)
    g.s1, g.x1 = s[-1, 0], x[-1, 0]
    g.moved = moved_things(g.e.bodies, s[0, 0], g.s1)
    v = View(g.e.path, g.goals, g.base, g.goal[0][0], g.states[0][-1], g.s1, g.nodes[0][-1], g.x1)
    if set(v.kinds) != {'free'}:
        raise ValueError('only for loose things: of a door the best picture must be known, use the search without --exact')
    work = v.work if work is None else work
    out, tries = np.arctan2(*(work[:2]-v.base[:2, 3])[::-1]), []
    for k, (up, far) in enumerate(PLACES):
        for side in SIDES:
            for part in (0, .25):
                a, target = out+np.radians(side), work+part*(v.wait-work)
                tries.append((side, (0, .04, .06, .06, .06)[k], target+[far*np.cos(a), far*np.sin(a), up], target))
    plain = types.SimpleNamespace(states=np.array(g.states), s1=np.array(g.s1), moved=g.moved, scene=dict(called=g.scene.get('called', ())), e=types.SimpleNamespace(bodies=g.e.bodies, hands=g.e.hands))
    args = Picture(g.e.path), v, plain, tries
    with ProcessPoolExecutor(workers, initializer=_prepare, initargs=args) as pool:
        return list(pool.map(_judged, range(len(tries)), chunksize=4)), work


def main(a):
    if a.shared:
        for name, place in zip(a.sims, shared(a.sims)):
            keep(name, place)
            print(json.dumps(dict(sim=name, **place)), flush=True)
        return
    for name in a.sims:
        try:
            if a.exact:
                place = exact(name)
                keep(name, place)
                print(json.dumps(dict(sim=name, **place)), flush=True)
                continue
            z = np.load(SIMS/name/f'{name}.npz')
            stand = json.loads(str(z['arm']))
            e = patient(name, bake=None, arm=stand)
            s, x, _ = play(e, z['goals'])
            e.close()
            v = view(name, e, z, s[:, 0], x[:, 0])
            place, told = v.find(sides(e.sim.scene))
            if a.check:
                place = stand['view']
                told = {k: round(float(n), 2) for k, n in v.sums(np.array(place['eye']), np.array(place['target'])).items()}
            else:
                keep(name, place)
            print(json.dumps(dict(sim=name, **told, eye=place['eye'], target=place['target'])), flush=True)
        except Exception as x:
            print(json.dumps(dict(sim=name, error=repr(x))), flush=True)


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('--check', action='store_true'); a.add_argument('--exact', action='store_true'); a.add_argument('--shared', action='store_true')
    main(a.parse_args())
