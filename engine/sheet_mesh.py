"""Build sheet nodes, hinges, seams and contact neighbourhoods."""
import numpy as np

from .mesh_geometry import quat_mat
from .sheet_skin import SKIN


NODE = np.dtype([('mass', 'f4'), ('area', 'f4'), ('stuff', 'i4'), ('flat', 'f4', 3)])
TRI = np.dtype([('v', 'i4', 3), ('stuff', 'i4'), ('inv', 'f4', 4), ('area', 'f4'), ('hinge', 'i4', 3), ('by', 'f4', (3, 3)), ('', 'i4', 3)])
HINGE = np.dtype([('v', 'i4', 4), ('stuff', 'i4'), ('near', 'i4', 4), ('k', 'f4'), ('by', 'f4', 4), ('width', 'f4'), ('high', 'f4'), ('tri', 'i4', 2), ('', 'i4', 2)])
SPOT = np.dtype([('v', 'i4', 2), ('area', 'f4')])


def grid(size, step):
    """Nodes (n x 2) and triangles of a rectangle, all diagonals the same way: such a net bends alike in all directions."""
    n = [max(1, round(s/step)) for s in size]
    x, y = (np.linspace(-s/2, s/2, k+1) for s, k in zip(size, n))
    p = np.stack(np.meshgrid(x, y, indexing='ij'), -1).reshape(-1, 2)
    i = np.arange((n[0]+1)*(n[1]+1)).reshape(n[0]+1, n[1]+1)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return p, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def double(p, tri, seam, gap):
    """Two equal pieces laid on each other and sewn together, face to the outside: trousers, a shirt, a pocket, a bag. As `net` of a sheet.
    p, tri: one piece, flat (n x 2) and counter-clockwise, as grid() gives it. seam: its nodes on the seams; every other edge stays open. gap: how far apart they lie, 2 x half of the cloth.
    The front keeps the numbers of p. Its node i has node back[i] below it (i itself on a seam)."""
    p, n, seam = np.asarray(p, float), len(p), np.unique(seam)
    inner = np.setdiff1d(np.arange(n), seam)
    back = np.arange(n)
    back[inner] = np.arange(n, n+len(inner))
    at = np.concatenate([np.c_[p, np.full(n, gap/2)], np.c_[p[inner], np.full(len(inner), -gap/2)]])
    at[seam, 2] = 0
    turned = tri[:, ::-1]
    return (at, np.concatenate([tri, back[turned]]), np.concatenate([p[tri], (p*[1, -1])[turned]])), back


def net(p, tri, stuffs, of, flat=None):
    """What the engine needs of a net of triangles (counter-clockwise), flat (n x 2) or with a shape of its own (n x 3): its own arrays, node numbers from 0. of: which of the stuffs each triangle is made of.
    flat: the net is sewn from pieces: where the corners of each triangle lie in its piece (triangles, 3, 2)."""
    q = p[tri] if flat is None else flat
    e1, e2 = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]
    if q.shape[2] == 3:                                  # each triangle in a frame of its own, x along its first edge
        up = np.cross(e1, e2)
        up /= np.linalg.norm(up, axis=1)[:, None]
        x = e1/np.linalg.norm(e1, axis=1)[:, None]
        y = np.cross(up, x)
        own_frame = lambda f, d: np.array([d @ x[f], d @ y[f]])
        e1, e2 = (np.stack([(e*x).sum(1), (e*y).sum(1)], 1) for e in (e1, e2))
    else:
        own_frame = lambda f, d: d
    det = e1[:, 0]*e2[:, 1]-e1[:, 1]*e2[:, 0]
    assert (det > 0).all()
    t = np.zeros(len(tri), TRI)
    t['v'], t['area'], t['stuff'] = tri, det/2, of
    t['inv'] = np.stack([e2[:, 1], -e2[:, 0], -e1[:, 1], e1[:, 0]], 1)/det[:, None]        # a, b, c, d: F = [e1 e2] [[a, b], [c, d]]
    area = np.bincount(tri.ravel(), np.repeat(det/6, 3), len(p))
    node = np.zeros(len(p), NODE)
    weight = np.array([m['weight'] for m in stuffs])[of]
    node['mass'], node['area'], node['flat'][:, :p.shape[1]] = np.bincount(tri.ravel(), np.repeat(det/6*weight, 3), len(p)), area, p
    for i in np.argsort([stuffs[k]['half'] for k in of], kind='stable'):      # where a wall changes, its nodes touch as its thickest part
        node['stuff'][tri[i]] = of[i]
    side = {(int(f[k]), int(f[(k+1) % 3])): (i, int(f[(k+2) % 3])) for i, f in enumerate(tri) for k in range(3)}
    inner = [(a, b) for a, b in side if a < b and (b, a) in side]
    number = {x: i for i, x in enumerate(inner)}
    # The curvature of a triangle is the sum over its edges of angle * length / (2 area) * m m', m across the edge; its energy is area/2 * curvature' D curvature.
    # An edge at the border has no angle.
    D = [np.array([[bx, nu, 0], [nu, by, 0], [0, 0, bxy]]) for bx, by, bxy, nu in map(bending, stuffs)]
    t['hinge'] = -1
    h = np.zeros(len(inner), HINGE)
    h['near'] = -1
    for i, (a, b) in enumerate(inner):
        h[i]['v'] = a, b, side[a, b][1], side[b, a][1]
        f = side[a, b][0]
        e = q[f][list(tri[f]).index(b)]-q[f][list(tri[f]).index(a)]
        h[i]['stuff'] = of[side[a, b][0]]
        h[i]['width'], h[i]['high'] = np.linalg.norm(e), min(det[side[a, b][0]], det[side[b, a][0]])
        for z, (f, _) in enumerate((side[a, b], side[b, a])):
            v, at = tri[f], dict(zip(tri[f].tolist(), q[f]))
            def bend(i, j):
                d = own_frame(f, at[j]-at[i])
                l = np.hypot(*d)
                x, y = d[1]/l, -d[0]/l
                return l/det[f]*np.array([x*x, y*y, 2*x*y])
            own, k = bend(a, b), 0
            c = next(j for j in range(3) if {int(v[j]), int(v[(j+1) % 3])} == {a, b})
            t[f]['hinge'][c], t[f]['by'][c], h[i]['tri'][z] = i, own, 4*f+c
            for j in range(3):
                pair = tuple(sorted((int(v[j]), int(v[(j+1) % 3]))))
                s = det[f]/2*own @ D[of[f]] @ bend(*pair)
                if pair == (a, b):
                    h[i]['k'] += s
                else:
                    if pair in number:
                        h[i]['near'][2*z+k], h[i]['by'][2*z+k] = number[pair], s
                    k += 1
    edges = np.array(sorted({tuple(sorted(x)) for x in side}))
    lies = np.array([sum(det[side[x][0]]/6 for x in ((a, b), (b, a)) if x in side) for a, b in edges.tolist()])
    spot = np.zeros(len(p)+len(edges), SPOT)
    spot['v'][:len(p), 0], spot['v'][:len(p), 1], spot['area'][:len(p)] = np.arange(len(p)), -1, area
    spot['v'][len(p):], spot['area'][len(p):] = edges, lies
    rim = np.array([x for x in side if (x[1], x[0]) not in side], int).reshape(-1, 2)
    s = np.zeros((2*len(tri)+2*len(rim), 3), SKIN)       # both sides, and a strip around
    n = len(tri)
    s['node'][:n], s['side'][:n] = tri, 1
    s['node'][n:2*n], s['side'][n:2*n] = tri[:, ::-1], -1
    a, b = rim.T
    s['node'][2*n::2], s['side'][2*n::2] = np.stack([b, a, a], 1), [2, 2, -2]
    s['node'][2*n+1::2], s['side'][2*n+1::2] = np.stack([b, a, b], 1), [2, -2, -2]
    return node, t, h, spot, s


def crossed(x, tri):
    """How many edges of a net run through a triangle that they have no corner in common with: 0, or the sheet has gone through itself (or through another sheet of the same net). x: places (n, 3), tri: (m, 3)."""
    x, tri = np.asarray(x, float), np.asarray(tri)
    e = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    lo, hi, low, high = x[tri].min(1), x[tri].max(1), x[e].min(1), x[e].max(1)
    order = np.argsort(lo[:, 0])
    first, last = np.searchsorted(lo[order, 0], low[:, 0]-(hi-lo)[:, 0].max(initial=0)), np.searchsorted(lo[order, 0], high[:, 0])
    k = np.repeat(np.arange(len(e)), last-first)
    f = order[np.arange(len(k))-np.repeat(np.cumsum(last-first)-(last-first), last-first)+np.repeat(first, last-first)]
    for near in (lambda k, f: (hi[f, 0] > low[k, 0]) & (lo[f, 1] < high[k, 1]) & (hi[f, 1] > low[k, 1]), lambda k, f: (lo[f, 2] < high[k, 2]) & (hi[f, 2] > low[k, 2]), lambda k, f: (tri[f][:, None] != e[k][:, :, None]).all((1, 2))):
        at = near(k, f)
        k, f = k[at], f[at]
    a, b, c = x[tri[f]].transpose(1, 0, 2)
    p, q, n = x[e[k, 0]], x[e[k, 1]], np.cross(b-a, c-a)
    s, t = ((p-a)*n).sum(1), ((q-a)*n).sum(1)
    at = s*t < 0
    a, b, c, p, q, n, s, t = (v[at] for v in (a, b, c, p, q, n, s, t))
    h = p+(q-p)*(s/(s-t))[:, None]
    return int(np.all([(np.cross(v-u, h-u)*n).sum(1) > 0 for u, v in ((a, b), (b, c), (c, a))], axis=0).sum())


def kin(tri, corners, v, far, whole=False):
    """Which triangles of a net can never touch which spots, because the net itself holds them close: a bool (spots, triangles). It counts how far they are from each other along the net, not in space: two layers sewn
    together at a seam are neighbours there and strangers a little further on. corners: where the corners of each triangle lie in the shape at rest (triangles, 3, 2 or 3), in pieces if it is sewn; v: the one or two nodes of
    each spot; far: closer than this (m). whole: straight through space (a solid)."""
    from scipy.sparse import coo_matrix                  # only here: Blender's Python, which builds the models, has no scipy
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.distance import cdist
    mid, m = corners.mean(1), len(tri)
    # Places: a node has one, but one in each piece that is sewn together in it.
    edge = {}
    for f, t in enumerate(tri.tolist()):
        for k in range(3):
            edge.setdefault((min(t[k], t[k-1]), max(t[k], t[k-1])), []).append((f, k))
    where = lambda f, i: corners[f][tri[f].tolist().index(i)]
    up = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]).reshape(m, -1)
    up /= np.linalg.norm(up, axis=1)[:, None]            # where the net at rest is folded back upon itself, the front of a shirt to its back, is a seam too
    joined = np.array([(a[0][0], b[0], all(np.allclose(where(a[0][0], i), where(b[0], i), atol=1e-7) for i in e) and up[a[0][0]] @ up[b[0]] > -.5) for e, a in edge.items() for b in a[1:]], int).reshape(-1, 3)
    net = coo_matrix((np.ones(len(joined)), joined[:, :2].T), (m, m))
    flat = joined[joined[:, 2] == 1]
    piece = np.zeros(m, int) if joined[:, 2].all() else connected_components(coo_matrix((np.ones(len(flat)), flat[:, :2].T), (m, m)), False)[1]
    of = {}                                              # node: its places (piece, x, y ..)
    for f, t in enumerate(tri.tolist()):
        for k, i in enumerate(t):
            y = (piece[f], *corners[f, k])
            if not any(np.allclose(y, z, atol=1e-7) for z in of.setdefault(i, [])):
                of[i].append(y)
    who, at = [], []
    for s, (a, b) in enumerate(v.tolist()):
        if b < 0:
            here = of.get(a, [])
        elif (min(a, b), max(a, b)) in edge:
            here = [(piece[f], *((np.array(where(f, a))+where(f, b))/2)) for f, _ in edge[min(a, b), max(a, b)]]
        else:
            here = [tuple((np.array(x)+y)/2) for x in of[a] for y in of[b] if x[0] == y[0]]
        who += [s]*len(here); at += here
    who, at = np.array(who), np.array(at)
    way = np.where(at[:, :1] == piece, cdist(at[:, 1:], mid), np.inf)
    for y in of.values():                                # across a seam, by way of the nodes on it
        for a in y:
            for b in y:
                if a is not b:
                    i, j = np.flatnonzero((at[:, 0] == a[0]) & (np.linalg.norm(at[:, 1:]-a[1:], axis=1) < far[who])), np.flatnonzero((piece == b[0]) & (np.linalg.norm(mid-b[1:], axis=1) < far.max()))
                    if len(i) and len(j):
                        k = np.ix_(i, j)
                        way[k] = np.minimum(way[k], np.linalg.norm(at[i, 1:]-a[1:], axis=1)[:, None]+np.linalg.norm(mid[j]-b[1:], axis=1))
    out = np.zeros((len(v), m), bool)
    np.logical_or.at(out, who, way < far[who, None])
    if whole:
        return out
    has = coo_matrix((np.ones(3*m), (tri.ravel(), np.repeat(np.arange(m), 3))), (int(tri.max())+1, m)).tocsr()
    own = (has[v[:, 0]]+has[np.where(v[:, 1] < 0, v[:, 0], v[:, 1])] > 0).toarray()
    step, now = ((net+net.T) > 0).astype(np.float32).tocsr(), own & out
    while True:                                          # only what hangs together: not the other lip of a slit
        more = (now | ((step @ now.T.astype(np.float32)).T > 0)) & out
        if (more == now).all():
            return now
        now = more


def bending(m):
    """Moment for curvature along x, along y, for twist, and what each of the first two does to the other."""
    x, y = m['bend']
    both = m['poisson']*(x*y)**.5
    return x, y, ((x*y)**.5-both)/2, both


def turned(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def lying(x):
    """Where the nodes of one sheet of a scene are at the start."""
    p = x['bricks'][0] if 'bricks' in x else x['net'][0] if 'net' in x else grid(x['size'], x['grid'])[0]
    if 'start' in x:
        return np.asarray(x['start'], float)
    if 'bricks' in x:
        if 'deflection' in x:
            return p+x['at']+x['deflection']*x['mode'][0]
        return p+x['at']
    return (p @ quat_mat(x['quat']).T if 'quat' in x else np.concatenate([p[:, :2] @ turned(x.get('yaw', 0)).T, p[:, 2:] if p.shape[1] == 3 else 0*p[:, :1]], 1))+np.array(x['at'])


def tops(scene):
    """The highest point of each sheet at the start: the hand waits above it (tools.run, over), and the compiled scene knows no sheets."""
    return [float(lying(x)[:, 2].max()) for x in scene.get('sheets', ())]


def far(p, w):
    """From a point to the nearest of the triangles w (n x 3 x 3)."""
    a, u, v = w[:, 0], w[:, 1]-w[:, 0], w[:, 2]-w[:, 0]
    n = np.cross(u, v)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    h, best = ((p-a)*n).sum(1), np.inf
    inner = np.ones(len(w), bool)
    for i in range(3):
        o, d = w[:, i], w[:, (i+1) % 3]-w[:, i]
        inner &= (np.cross(d, p-o)*n).sum(1) >= 0
        t = np.clip(((p-o)*d).sum(1)/np.maximum((d*d).sum(1), 1e-30), 0, 1)
        best = min(best, np.linalg.norm(o+t[:, None]*d-p, axis=1).min())
    return min(best, abs(h[inner]).min()) if inner.any() else best
