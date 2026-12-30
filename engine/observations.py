"""Measure cloth, grains and liquid for scene success rules."""
import numpy as np
from engine.soft import far, grid


NEAR = .0015                                             # m between the surface of a sheet and a thing: closer than this they touch
CELL = .005                                              # m: what is seen from above is counted in squares of this size


class Sheet:
    def __init__(self, r, name, i=-1):
        soft = r.e.soft
        q = soft.names.index(name)
        x, part = r.e.sim.scene['sheets'][q], soft.parts[q]
        offset = len(r.e.cable['x']) if r.e.cable else 0
        self.r, self.i, self.x = r, i, r.nodes[:, offset+part.start:offset+part.stop]
        self.p = self.x[i].astype(float)                 # where each node is now
        net = x['net'] if 'net' in x else grid(x['size'], x['grid'])
        self.tri, self.sewn, self.parts = np.asarray(net[1]), len(net) == 3, x.get('parts', {})
        self.flat = np.asarray(net[2 if self.sewn else 0], float)[..., :2]                  # and in the flat sheet: of a garment, the corners of each triangle in its piece
        self.half = np.array([soft.sheets[k]['half'] for k in soft.stuffs])[soft.arrays[0]['stuff'][part]]     # half the thickness at each node: a hem is thinner
        a, b, c = (self.flat if self.sewn else self.flat[self.tri]).transpose(1, 0, 2)
        self.area = abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]).sum()/2          # m2, spread out

    # its own parts
    def part(self, name):
        """The nodes that the scene has given a name, `parts={'waist': [...]}`, in the order given there."""
        return self.p[np.asarray(self.parts[name], int)]

    def cut(self):
        """The flat sheet, for the names of its edges and corners."""
        if self.sewn:
            raise ValueError(f"a garment has no edge 'left' or corner of its own: name its nodes in the scene, parts={{'waist': [...]}}, and ask c.part('waist'); this one names {sorted(self.parts)}")
        return self.flat

    def edge(self, side):
        """The nodes along one edge, 'left', 'right', 'front' or 'back', in order."""
        k, end = {'left': (0, -1), 'right': (0, 1), 'front': (1, -1), 'back': (1, 1)}[side]
        u = self.cut()[:, k]*end
        on = np.flatnonzero(u > u.max()-1e-6)
        return self.p[on[np.argsort(self.flat[on, 1-k])]]

    def corner(self, side, end):
        """One corner: corner('left', 'front')."""
        sign = dict(left=-1, right=1, front=-1, back=1)
        return self.p[np.argmax(self.cut() @ [sign[side], sign[end]])]

    def corners(self):
        """All four, going round: left front, right front, right back, left back."""
        return np.array([self.corner(*k) for k in (('left', 'front'), ('right', 'front'), ('right', 'back'), ('left', 'back'))])

    def apart(self, one, other):
        """How far two edges lie from each other, seen from above, on average along them: 0 when the fold is exact. Runs the way that fits better, so it does not matter how the sheet was turned over."""
        a, b = self.edge(one)[:, :2], self.edge(other)[:, :2]
        b = b[np.rint(np.linspace(0, len(b)-1, len(a))).astype(int)]
        return float(min(np.linalg.norm(a-b, axis=1).mean(), np.linalg.norm(a-b[::-1], axis=1).mean()))

    # seen from above
    def above(self, lo, hi):
        """How many layers lie over each square of CELL between two corners (x, y) of a rectangle: an array [x, y]."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n = np.maximum(1, np.rint((hi-lo)/CELL).astype(int))
        out, step = np.zeros(n, int), (hi-lo)/n
        for t in self.p[self.tri][:, :, :2]:
            a, u, v = t[0], t[1]-t[0], t[2]-t[0]
            det = u[0]*v[1]-u[1]*v[0]
            i, j = np.maximum(0, np.ceil((t.min(0)-lo)/step-.5)).astype(int), np.minimum(n-1, np.floor((t.max(0)-lo)/step-.5)).astype(int)
            if abs(det) < 1e-12 or (i > j).any():        # it stands on edge
                continue
            x, y = np.meshgrid(lo[0]+(np.arange(i[0], j[0]+1)+.5)*step[0]-a[0], lo[1]+(np.arange(i[1], j[1]+1)+.5)*step[1]-a[1], indexing='ij')
            s, w = (x*v[1]-y*v[0])/det, (y*u[0]-x*u[1])/det
            out[i[0]:j[0]+1, i[1]:j[1]+1] += (s >= 0) & (w >= 0) & (s+w < 1)
        return out

    def spread(self):
        """Seen from above, the part of its own size it takes up: 1 flat, 1/2 folded once, 1/4 folded twice, less in a heap. The size counts all cloth in it: trousers laid flat are 1/2."""
        return float((self.above(self.p[:, :2].min(0)-CELL, self.p[:, :2].max(0)+CELL) > 0).sum()*CELL**2/self.area)

    def layers(self, n):
        """Of the ground it takes up, the part that lies under exactly n layers. Folded twice, neatly: layers(4) > .8."""
        k = self.above(self.p[:, :2].min(0)-CELL, self.p[:, :2].max(0)+CELL)
        return float((k == n).sum()/max(1, (k > 0).sum()))

    def covers(self, name):
        """The part of a thing that is under the sheet, seen from above: its whole outline counts (a table top, a box, a plate)."""
        p = surfaces(self.r, name, self.i).reshape(-1, 3)
        lo, hi = p[:, :2].min(0), p[:, :2].max(0)
        return float((self.above(lo, hi)[inside(p[:, :2], lo, hi)] > 0).mean())

    # against other things
    def hangs(self, name, way):
        """How far it hangs down on one side of a bar, hook or edge, below that thing's top: way=(x, y) points from the thing to that side. 0: nothing hangs there."""
        p = surfaces(self.r, name, self.i).reshape(-1, 3)
        way = np.asarray(way, float)/np.linalg.norm(way)
        there = self.p[(self.p[:, :2]-(p[:, :2].min(0)+p[:, :2].max(0))/2) @ way > 0]
        return float(max(0., p[:, 2].max()-there[:, 2].min())) if len(there) else 0.

    def gap(self, name):
        """The least distance between the sheet's surface and a thing, body or fixed, at most .05: below NEAR they touch."""
        w, best = surfaces(self.r, name, self.i), .05
        lo, hi = w.min(1), w.max(1)
        q = np.c_[self.p, self.half]
        t = q[self.tri]
        p, half = np.split(np.unique(np.concatenate([q, *[(t[:, k]+t[:, k-1])/2 for k in range(3)], t.mean(1)]), axis=0), [3], 1)
        half = half[:, 0]
        off = np.linalg.norm(p-np.clip(p, lo.min(0), hi.max(0)), axis=1)-half
        for k in np.argsort(off, kind='stable'):
            if off[k] >= best or best < 0:       # the rest is farther; or it touches already
                break
            near = np.linalg.norm(p[k]-np.clip(p[k], lo, hi), axis=1)-half[k] < best
            if near.any():
                best = min(best, far(p[k], w[near])-half[k])
        return float(best)

    def touches(self, name):
        return self.gap(name) < NEAR

    def inside(self, name, deep=0., part=None):
        """The part of the sheet (or of one named part of it) that is in a basket, drawer, box or drum: within its outline and at least `deep` below its rim, however the thing is turned."""
        p, q = surfaces(self.r, name, self.i).reshape(-1, 3), self.p if part is None else self.part(part)
        R, t = self.r.frame(name, self.i)
        p, q = (p-t) @ R, (q-t) @ R
        return float(np.mean(((q > p.min(0)) & (q < p.max(0)-[0, 0, deep])).all(1)))

    # over time
    def let_go(self):
        """No hand touches it."""
        return not any(self.touches(b['name']) for b in self.r.e.bodies if b['kind'] in ('gripper', 'link'))

    def still(self, last=.5):
        """The farthest that any point has moved in the last seconds, in m: below .005 it is at rest, a free corner swings by a millimetre for long."""
        n = min(len(self.x)-1, round(100*last))
        return float(np.linalg.norm(self.x[-1]-self.x[-1-n], axis=1).max())

    def lifted(self):
        """How high all of it has ever been above where its lowest point began: 0 when it was only pulled along the table."""
        low = self.x[..., 2].min(1)
        return float(low.max()-low[0])


def surfaces(r, name, i=-1):
    """The triangles (n x 3 x 3) of a body or a fixed object, in the room, at tick i."""
    z = np.load(r.e.path)
    p = z['pos']
    if name in r.e.names:
        R, t = r.frame(name, i)
        return p[z['body'] == r.index(name)].astype(float) @ R.T+t
    mine = [k for k, q in enumerate(r.e.meta['parts']) if q['name'] == name or q['name'].startswith(name+'/')]
    if not mine:
        raise ValueError(f'nothing here is called {name}')
    return p[np.isin(z['part'], mine)].astype(float)


def inside(p, lo, hi):
    """Which squares of CELL lie in the convex outline of points (n x 2)."""
    n = np.maximum(1, np.rint((hi-lo)/CELL).astype(int))
    x = np.stack(np.meshgrid(*[lo[k]+(np.arange(n[k])+.5)*(hi[k]-lo[k])/n[k] for k in (0, 1)], indexing='ij'), -1)
    from scipy.spatial import ConvexHull                 # only here: Blender's Python, which builds the models, has no scipy
    e = ConvexHull(p).equations
    return (x @ e[:, :2].T+e[:, 2] <= 1e-9).all(-1)


# Counts and distances for containers of grains and liquids.



class Hollow:
    """The hollow of a thing, in the frame of its mesh: cells which, in a cut across `up`, are walled in on all sides."""
    def __init__(self, tri, name):
        from scipy.ndimage import binary_fill_holes, distance_transform_edt
        lo, hi = tri.min((0, 1)), tri.max((0, 1))
        self.cell = c = float(np.clip((hi-lo).max()/150, .0005, .002))
        self.lo = lo-2*c
        n = np.ceil((hi-self.lo)/c).astype(int)+2
        self.wall = np.zeros(n, bool)
        while True:                                      # triangles in halves until all are small
            side = np.linalg.norm(tri-np.roll(tri, -1, 1), axis=2)
            i, long = side.argmax(1), side.max(1) > 6*c
            if not long.any():
                break
            r = tri[long][np.arange(long.sum())[:, None], (i[long, None]+np.arange(3)) % 3]
            m = (r[:, :1]+r[:, 1:2])/2
            tri = np.concatenate([tri[~long], np.concatenate([r[:, :1], m, r[:, 2:]], 1), np.concatenate([m, r[:, 1:]], 1)])
        u, v = np.meshgrid(np.arange(17)/16, np.arange(17)/16)
        u, v = u[u+v <= 1+1e-9], v[u+v <= 1+1e-9]
        w = np.stack([1-u-v, u, v], 1)
        for k in range(0, len(tri), 20000):
            self.wall[tuple(self.at(np.einsum('kc,ncx->nkx', w, tri[k:k+20000]).reshape(-1, 3)).T)] = True
        self.room = np.stack([binary_fill_holes(self.wall[:, :, k]) for k in range(n[2])], 2) & ~self.wall
        self.top = np.where(self.room.any(2), n[2]-1-self.room[:, :, ::-1].argmax(2), -1)      # the highest cell of it in each column
        if not self.room.any():
            raise ValueError(f'{name} has no hollow: no cut across it is walled in on all sides')
        _, self.free = distance_transform_edt(self.wall, return_indices=True)       # for a place in the cell of a wall: the nearest cell beside it

    def at(self, p):
        return np.clip(((p-self.lo)/self.cell).astype(int), 0, np.array(self.wall.shape)-1)

    def holds(self, p, down, link, heap):
        """Which of these places are in it. down: where gravity points, in its frame. link: places closer than this touch. heap: how far above the hollow what touches still counts."""
        n = np.array(self.wall.shape)
        box = ((p > self.lo) & (p < self.lo+n*self.cell)).all(1)
        i = self.at(p)
        i = np.where(self.wall[tuple(i.T)][:, None], self.free[(slice(None), *i.T)].T, i)
        there = box & self.room[tuple(i.T)]
        # A floor below: on the way down a wall comes before the open air.
        q, open_, landed = p[there].copy(), np.ones(there.sum(), bool), np.zeros(there.sum(), bool)
        for _ in range(int(2*np.linalg.norm(n))):
            q[open_] += down*self.cell/2
            gone = ((q < self.lo) | (q >= self.lo+n*self.cell)).any(1)
            hit = open_ & ~gone & self.wall[tuple(self.at(q).T)]
            open_ &= ~hit & ~gone
            landed |= hit
            if not open_.any():
                break
        there[np.flatnonzero(there)[~landed]] = False
        # What lies on it.
        k = self.at(p)
        top = self.top[k[:, 0], k[:, 1]]
        over = np.flatnonzero(~there & ((p[:, :2] > self.lo[:2]) & (p[:, :2] < (self.lo+n*self.cell)[:2])).all(1) & (top >= 0) & (p[:, 2] > self.lo[2]) & (p[:, 2]-(self.lo[2]+(top+1)*self.cell) < heap))
        if len(over) and there.any():
            from scipy.spatial import cKDTree
            new = np.flatnonzero(there)
            while len(new) and len(over):
                near = np.isfinite(cKDTree(p[new]).query(p[over], distance_upper_bound=link)[0])
                new, over = over[near], over[~near]
                there[new] = True
        return there


def hollow(r, name):
    """Found once for every thing, and kept with the engine. In the frame of its body; of a fixed thing: in the room, so it has to stand upright there."""
    kept = r.e.__dict__.setdefault('hollows', {})
    if name not in kept:
        tri = surfaces(r, name)
        if name in r.e.names:
            R, t = r.frame(name)
            tri = (tri-t) @ R
        kept[name] = Hollow(tri, name)
    return kept[name]


class Bulk:
    def __init__(self, r, x, i, link, heap):
        self.r, self.i, self.x, self.link, self.heap = r, i, x, link, heap
        self.p = x[i].astype(float)                      # where each is now

    def within(self, name):
        """Which of them are in it (one True or False each)."""
        p, down, h = self.p, np.array([0, 0, -1.]), hollow(self.r, name)
        if name in self.r.e.names:
            R, t = self.r.frame(name, self.i)
            p, down = (p-t) @ R, down @ R
        return h.holds(p, down, self.link, self.heap)

    def number(self, name):
        return int(self.within(name).sum())

    def upon(self, name):
        """Which of them lie on it (one True or False each): above its surface and touching it, or touching one that does, within its outline seen from above."""
        from scipy.spatial import ConvexHull, cKDTree
        from engine.soft import far
        tri, half = surfaces(self.r, name, self.i), self.link/2
        e = ConvexHull(tri.reshape(-1, 3)[:, :2]).equations
        over = (self.p[:, :2] @ e[:, :2].T+e[:, 2] <= 0).all(1)
        n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        up = tri[n[:, 2] > .2*np.linalg.norm(n, axis=1)]                     # what of it looks upwards
        lo, hi, there = up.min(1), up.max(1), np.zeros(len(self.p), bool)
        for k in np.flatnonzero(over):
            p = self.p[k]
            near = ((lo < p+half) & (hi > p-[half, half, half]) & (lo[:, [2]] < p[2]+.001)).all(1)
            there[k] = near.any() and far(p, up[near]) < half
        new, rest = np.flatnonzero(there), np.flatnonzero(over & ~there)
        while len(new) and len(rest):
            near = np.isfinite(cKDTree(self.p[new]).query(self.p[rest], distance_upper_bound=self.link)[0])
            new, rest = rest[near], rest[~near]
            there[new] = True
        return there

    def outside(self, names):
        there = np.zeros(len(self.p), bool)
        for name in names:
            there |= self.within(name)
        return int((~there).sum())

    def still(self, last=.5):
        """The farthest that any of them has moved in the last seconds, in m."""
        return float(np.linalg.norm(self.x[-1]-self.x[-1-min(len(self.x)-1, round(100*last))], axis=1).max())


class Grains(Bulk):
    """The grains of one line of the scene: `p.n` of them, `p.p` their places."""
    def __init__(self, r, name, i=-1):
        g = r.e.loose
        k = g.names.index(name)
        wide = 2*float(g.shapes[k]['bound'])
        super().__init__(r, r.nodes[:, g.parts[k]], i, 1.1*wide, 5*wide)
        self.n = len(self.p)

    def inside(self, name):
        return self.number(name)

    def on(self, name):
        """How many lie on a thing without a rim all around: a spatula, a scoop, a board."""
        return int(self.upon(name).sum())

    def beside(self, *names):
        """How many are in none of these."""
        return self.outside(names)


class Water(Bulk):
    """The liquid of the scene: `w.ml` of it in all."""
    def __init__(self, r, i=-1):
        q = r.e.liquid
        super().__init__(r, r.nodes, i, 1.5*q.d, 1.5*q.d)
        self.each = q.volume*1e6
        self.ml = self.each*len(self.p)

    def inside(self, name):
        return self.each*self.number(name)

    def beside(self, *names):
        """ml that are in none of these: spilled, or still in the air."""
        return self.each*self.outside(names)


def along(e, old, new):
    """The start has moved things from one state of the bodies to another: grains and water that are in them, or lie on them, go with them."""
    from engine.compile import quat_mat
    from tools.run import Replay
    x = e.nodes()[:1, :, :3]
    r, left = Replay(e, old[None], x, None), np.ones(x.shape[1], bool)
    for i, b in enumerate(e.bodies):
        if b['kind'] != 'free' or np.allclose(old[i, :7], new[i, :7], atol=1e-7):
            continue
        name, turn = e.names[i], quat_mat(new[i, 3:7].astype(float)) @ quat_mat(old[i, 3:7].astype(float)).T
        there = []
        for x in [r.grains(n, 0) for n in e.loose.names] if e.loose else [r.liquid(0)]:
            here = x.upon(name)
            try:
                here |= x.within(name)
            except ValueError:                           # it has no hollow
                pass
            there.append(here)
        there = np.concatenate(there) & left             # once, also what is in a cup in a bowl
        left &= ~there
        (e.loose or e.liquid).carry(there, turn, new[i, :3]-turn @ old[i, :3].astype(float))
