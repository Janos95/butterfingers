"""Build thin walls and stiff sheet patches for cups, boxes and paper."""
from collections import deque
import numpy as np
from engine.materials import MU, WALLS


LOT = np.dtype([(k, 'i4') for k in 'wall n first prev next at sweep'.split()])  # SLot in soft.h. A block: its wall; nodes; where they begin in the order of all; the blocks before and after it; where its numbers are kept
WALL = np.dtype([(k, 'i4') for k in 'start end lot lots tri tris hinge hinges'.split()])         # SWall
AIR_GAP = .0002                                          # m: so far off its surface a hard wall begins to push; at 1 kPa it is about half of that


def material(name, thick):
    """A wall of this plastic, so thick (m), as a stuff of the engine."""
    m = WALLS[name]
    e, nu = m['young'], m['nu']
    k, b = e*thick/(1-nu**2), e*thick**3/12/(1-nu**2)
    return dict(weight=m['density']*thick, along=k, across=k, both=nu*k, shear=k*(1-nu)/2, lock=0., bend=(b, b), poisson=nu, slow=0., bends=0., stuck=0., rub=(0., 0., 0.), grow=0., fold=0.,
                half=thick/2+AIR_GAP, core=max(0., thick/2-AIR_GAP/2), firm=1e3, side=1e8, mu=MU[m['mu']], crease=0.)


def name(plastic, thick):
    return f'{plastic} {thick*1e3:g} mm'


def angles(x, hinge):
    """How far each hinge is bent when the nodes are at x: as soft_tick.h measures it."""
    a, b, c, d = (x[hinge['v'][:, i]] for i in range(4))
    e = b-a
    n1, n2 = np.cross(e, c-a), np.cross(d-a, e)
    return np.arctan2((np.cross(n1, n2)*e).sum(1)/np.maximum(np.linalg.norm(e, axis=1), 1e-30), (n1*n2).sum(1))


def lots(tri, x, walls):
    """Blocks of nodes in which each has to do only with the one before and after it. walls: (first node, past the last) of each. Bending reaches two neighbours far, so a block is two rings of them,
    counted from the open rim, or from one end of the longest side (x: the nodes at rest).
    Returns the blocks, the nodes in their order, the seat of each node (block or -1, place in it), and how many float4 a factor and a vector have. Rows are filled up to whole float4."""
    n = len(x)
    near = [set() for _ in range(n)]
    for t in tri:
        for i in t:
            near[i].update(t)
    lot, who, seat = [], [], np.full((n, 2), -1, np.int32)
    for w, (a, z) in enumerate(walls):
        edges = {(int(t[i]), int(t[j])) for t in tri[(tri[:, 0] >= a) & (tri[:, 0] < z)] for i, j in ((0, 1), (1, 2), (2, 0))}
        rim = sorted({i for e in edges if e[::-1] not in edges for i in e})
        if not rim:
            y = x[a:z, np.ptp(x[a:z], 0).argmax()]
            rim = (a+np.flatnonzero(y < y.min()+1e-6)).tolist()
        far = {i: 0 for i in rim}
        ring, d = sorted(far), 0
        while ring:
            d += 1
            ring = sorted({j for i in ring for j in near[i]}-far.keys())
            far.update((i, d) for i in ring)
        assert len(far) == z-a, 'a wall in two pieces'
        last = max(far.values())//2
        for b in range(last+1):
            own = [i for i in range(a, z) if far[i]//2 == b]
            seat[own] = np.stack([np.full(len(own), len(lot)), np.arange(len(own))], 1)
            lot.append((w, len(own), len(who), len(lot)-1 if b else -1, len(lot)+1 if b < last else -1, 0, 0))
            who += own
    lot, at, sweep = np.array(lot, LOT), 0, 0
    for b in lot:
        b['at'], b['sweep'] = at, sweep
        at += 3*b['n']*(fours(b['n'])+sum(fours(lot[k]['n']) for k in (b['prev'], b['next']) if k >= 0))
        sweep += fours(b['n'])
    return lot, np.array(who, np.int32), seat, int(at), int(sweep)


def fours(n):
    return (3*int(n)+3)//4


def stages(lot):
    """The rows of all blocks, those that are worked on together one after another: 1024 * block + row; and where each stage begins."""
    depth = []
    for b in lot:
        depth.append(depth[b['prev']]+1 if b['prev'] >= 0 else 0)
    line = [[1024*i+r for i, b in enumerate(lot) if depth[i] == s for r in range(3*b['n'])] for s in range(max(depth)+1)]
    return np.concatenate(line).astype(np.int32), np.cumsum([0]+[len(x) for x in line]).astype(np.int32)


def stiffness(node, tri, hinge, stuff, rest, h):
    """What a change of the speeds does to the momenta within a substep, for sheets as they are at rest (doubles): mass + h2 * stiffness."""
    n = len(node)
    A, x = np.zeros((n, n, 3, 3)), node['flat'].astype(float)
    i = np.arange(n)
    A[i, i] += node['mass'].astype(float)[:, None, None]*np.eye(3)
    for t in tri:
        m, v = stuff[t['stuff']], t['v']
        a = t['inv'].astype(float)
        e1, e2 = x[v[1]]-x[v[0]], x[v[2]]-x[v[0]]
        u, w = e1*a[0]+e2*a[2], e1*a[1]+e2*a[3]
        g = np.array([[-a[0]-a[2], -a[1]-a[3]], a[:2], a[2:]])
        B = np.stack([np.outer(g[:, 0], u), np.outer(g[:, 1], w), np.outer(g[:, 1], u)+np.outer(g[:, 0], w)])                  # strain (3) by corner by direction
        D = np.array([[m['along'], m['both'], 0], [m['both'], m['across'], 0], [0, 0, m['shear']]], float)
        A[np.ix_(v, v)] += t['area']*(h*h*(1+m['stuck'])+h*m['slow'])*np.einsum('kix,kl,ljy->ijxy', B, D, B)
    G = []
    for y in hinge:
        a, b, c, d = x[y['v']]
        e = b-a
        n1, n2, l = np.cross(e, c-a), np.cross(d-a, e), np.linalg.norm(e)
        gc, gd = -l/(n1 @ n1)*n1, -l/(n2 @ n2)*n2
        uc, ud = (c-a) @ e/l**2, (d-a) @ e/l**2
        G.append(np.stack([-(1-uc)*gc-(1-ud)*gd, -uc*gc-ud*gd, gc, gd]))
    for i, y in enumerate(hinge):
        m = stuff[y['stuff']]
        s = h*h*(1+m['stuck'])+h*m['bends']
        A[np.ix_(y['v'], y['v'])] += s*y['k']*np.einsum('ix,jy->ijxy', G[i], G[i])
        for j, by in zip(y['near'], y['by']):
            if j >= 0:
                A[np.ix_(y['v'], hinge[j]['v'])] += s*by*np.einsum('ix,jy->ijxy', G[i], G[j])
    return A


def factor(A, lot, who, size):
    """For every block, by rows: the inverse of what is left of it once the one before is gone; how it hangs on the one before; how the one after hangs on it. As shell_factor in engine/cuda/shell.h."""
    out, left = np.zeros((size, 4), np.float32), None
    for b in lot:
        own = who[b['first']:b['first']+b['n']]
        m, d = 3*b['n'], b['at']
        D = A[np.ix_(own, own)].transpose(0, 2, 1, 3).reshape(m, m)
        if b['prev'] >= 0:
            p = lot[b['prev']]
            back = who[p['first']:p['first']+p['n']]
            E = A[np.ix_(own, back)].transpose(0, 2, 1, 3).reshape(m, 3*p['n'])
            F = E @ left
            D = D-F @ E.T
            fill(out, d+m*fours(b['n']), F)
            fill(out, p['at']+3*p['n']*(fours(p['n'])+(fours(lot[p['prev']]['n']) if p['prev'] >= 0 else 0)), F.T)
        left = np.linalg.inv(D)
        left = (left+left.T)/2
        fill(out, d, left)
    return out


def fill(out, at, x):
    w = (x.shape[1]+3)//4
    out[at:at+len(x)*w].reshape(len(x), 4*w)[:, :x.shape[1]] = x


def walls(node, tri, hinge, stuff, spans, h):
    """All that the engine needs of the thin walls: spans has, of each, its first node and past the last, the same of its triangles and its hinges. Substeps of h seconds."""
    if not spans:
        z = np.zeros(1, np.int32)
        return [0]*5, np.zeros(1, WALL), np.zeros(1, LOT), z, z, z, np.zeros((1, 4), np.float32)
    lot, who, seat, size, sweep = lots(tri['v'], node['flat'], [x[:2] for x in spans])
    wall = np.array([(a, b, *np.flatnonzero(lot['wall'] == i)[[0, -1]]+[0, 1], *rest) for i, (a, b, *rest) in enumerate(spans)], WALL)
    line, stage = stages(lot)
    out = np.zeros((size, 4), np.float32)
    for w in wall:                                       # equal walls have equal factors, but this takes no time worth saving
        a, b = w['start'], w['end']
        t, y, own = tri[w['tri']:w['tris']].copy(), hinge[w['hinge']:w['hinges']].copy(), lot[w['lot']:w['lots']].copy()
        t['v'] -= a; y['v'] -= a; y['near'][y['near'] >= 0] -= w['hinge']
        first = own['at'][0]
        own['at'] -= first; own['first'] -= own['first'][0]
        for k in ('prev', 'next'):
            own[k][own[k] >= 0] -= w['lot']
        flat = node[a:b]
        n = int(lot['at'][w['lots']]) if w['lots'] < len(lot) else size
        order = who[lot['first'][w['lot']]:][:b-a]-a
        out[first:n] = factor(stiffness(flat, t, y, stuff, flat['flat'].astype(float), h), own, order, n-first)
    return [len(wall), len(lot), len(stage)-1, size, sweep], wall, lot, seat.ravel(), line, stage, out


CAP = dict(long=.190, wide=.156, high=.115, side=1.12)       # m; the brim reaches `side` radians to each side of the front, x


def cap_edge(y):
    """Height of the cap's lower edge: the brim is bent down at its sides."""
    return .004-.016*(y/.078)**2


# Split stiff paper into patches for the implicit solve.



ROWS, MANY = 4, 16                                       # rows of nodes in a column; nodes in a piece


def ways(near, seeds, inside):
    """How many steps along the net each of `inside` is from the nearest seed, and from which."""
    far, whose = {i: 0 for i in seeds}, {i: k for k, i in enumerate(seeds)}
    line = deque(seeds)
    while line:
        i = line.popleft()
        for j in near[i]:
            if j in inside and j not in far:
                far[j], whose[j] = far[i]+1, whose[i]
                line.append(j)
    return far, whose


def pieces(near, own, x):
    """These nodes in groups of about MANY that hang together: cut across their longest direction; a ring (of a cup) by the angle; what is neither, by the way along the net."""
    left, out = set(own), []
    while left:                                          # a column can be in several parts
        part = sorted(ways(near, [min(left)], left)[0])
        left -= set(part)
        k = max(1, round(len(part)/MANY))
        y = x[part]-x[part].mean(0)
        u, v = np.linalg.svd(y, full_matrices=False)[2][:2]
        for at in (y @ u, np.arctan2(y @ v, y @ u)):
            at = np.unique(np.round(at/max(np.ptp(at), 1e-9), 4), return_inverse=True)[1].ravel()
            of = at*k//(at.max()+1)
            groups = [[i for i, q in zip(part, of) if q == g] for g in range(k)]
            if all(g and len(ways(near, g[:1], set(g))[0]) == len(g) for g in groups):
                break
        else:
            seeds = part[:1]
            while len(seeds) < k:                        # the farthest from all others
                far = ways(near, seeds, set(part))[0]
                seeds.append(max(part, key=lambda i: (far[i], -i)))
            whose = ways(near, seeds, set(part))[1]
            groups = [[i for i in part if whose[i] == g] for g in range(k)]
        out += groups
    return out


def patches(tri, x, spans, hinge, fixed):
    """spans: (first node, past the last) of every sheet that is to have them; x: the nodes at rest; tri, hinge: of all sheets; fixed: nodes that nothing moves, they belong to no piece. What the engine wants: counts, blocks, and lists of integers."""
    n = len(x)
    if not spans:
        z = np.zeros(1, np.int32)
        return [0]*5, np.zeros(1, LOT), z, z, z, z, z, z, z
    near = [set() for _ in range(n)]
    for t in tri:
        for i in t:
            near[i].update(int(j) for j in t)
    near = [sorted(s-{i}) for i, s in enumerate(near)]
    lot, group, of = [], [], np.full(n, -1, np.int32)
    for w, (a, z) in enumerate(spans):
        left = set(range(a, z))
        first = True
        while left:                                      # its parts, if it has several
            part = sorted(ways(near, [min(left)], left)[0])
            left -= set(part)
            y = x[part, np.ptp(x[part], 0).argmax()]
            far = ways(near, [i for i, q in zip(part, y) if q < y.min()+1e-6], set(part))[0]
            most = max(far.values())+1
            many = max(1, most//ROWS) if most % ROWS < 3 else most//ROWS+1
            for b in range(many):
                own = [i for i in part if min(far[i]//ROWS, many-1) == b and not fixed[i]]
                got = pieces(near, own, x) or [[]]             # a block without a node: then it is a piece that nothing holds, see `more` in patch.h
                for g in got:
                    of[g] = len(group)
                    group.append(g)
                lot.append((w, 2*len(got), 2*(len(group)-len(got)), len(lot)-1 if b else -1, len(lot)+1 if b < many-1 else -1, 0, 0))     # two times three numbers for each piece
    lot, at, sweep = np.array(lot, LOT), 0, 0
    for b in lot:
        b['at'], b['sweep'] = at, sweep
        at += 3*b['n']*(fours(b['n'])+sum(fours(lot[k]['n']) for k in (b['prev'], b['next']) if k >= 0))
        sweep += fours(b['n'])
    home = np.repeat(np.arange(len(lot)), lot['n']//2).astype(np.int32)                                # the block of each piece
    first = np.cumsum([0]+[len(g) for g in group]).astype(np.int32)

    def across(v):                                       # of each piece: the triangles or hinges it shares with others
        q = of[v]
        cut = np.flatnonzero((q != q[:, :1]).any(1))
        lists = [[] for _ in group]
        for i in cut:
            for k in sorted(set(q[i].tolist())-{-1}):
                lists[k].append(int(i))
        assert all(abs(home[a]-home[b]) <= 1 for i in cut for a in q[i] for b in q[i] if min(a, b) >= 0)
        return np.cumsum([0]+[len(k) for k in lists]).astype(np.int32), np.array([i for k in lists for i in k], np.int32)
    tf, tl = across(tri)
    hf, hl = across(hinge['v']) if len(hinge) else (np.zeros(len(group)+1, np.int32), np.zeros(0, np.int32))
    line, stage = stages(lot)
    return [len(group), len(lot), len(stage)-1, int(at), int(sweep)], lot, of, first, np.concatenate(group).astype(np.int32), np.concatenate([home, tf, hf]), np.concatenate([tl, hl, [0]]).astype(np.int32), line, stage
