"""How far every two objects are apart at the start, and what cuts into what, scenery included.

    python -m tools.initial_clearance NAME [NAME ...]              pairs that cut into each other deeper than .5 mm (--deep), worst first
    python -m tools.initial_clearance NAME -v                      also every pair closer than 5 mm (--near)
    python -m tools.initial_clearance NAME --of spoon cup          only pairs with these objects

Exit code 1 if anything cuts. Runs on the CPU and needs no seat; 2-20 s a sim, several times that with -v. Joints stand where the scene puts them; hands and cables are left out. A line reads

    cut  12.31 mm  wipes/pack  tray/tray  at -0.171 0.330 0.044        (a stirrer_out that had the wipes pack through the wall of the tray)
    gap   0.42 mm  stirrer/spoon* cup/mug  at ...                      (* moves)

The depth is how far the surface of one closed part lies inside the other, at the worst point. Things that rest on each other show about 0. A part
that moves and starts with a cut of more than .5 mm gets thrown or locked by the engine: move it. Scenery in scenery harms
nothing but the picture; a cupboard let into a wall is meant, a chair leg through a carton is not. Look at the place before you call it wrong.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import contextlib
import io
import json
import sys

import numpy as np

from engine.compile import load, quat_mat


def scene_parts(name):
    """Closed parts of a sim in the world at the start: (object, part name, moves, triangles)."""
    with contextlib.redirect_stdout(io.StringIO()):      # it may have to compile
        _, built = load(name)
    z = np.load(built)
    meta = json.loads(str(z['meta']))
    out = []
    for i, p in enumerate(meta['parts']):
        body = meta['bodies'][p['body']]
        if body['kind'] in ('gripper', 'link', 'cable'):
            continue
        pose = np.asarray(body['pose'], float)
        tri = z['pos'][z['part'] == i].astype(float) @ quat_mat(pose[3:]).T+pose[:3]
        out.append((p['name'].split('/')[0], p['name'], body['kind'] != 'static', tri))
    return out


def signed_distance(points, tri):
    """Distance of points to a closed mesh, negative inside."""
    o = tri.mean((0, 1))                                 # single precision around the middle: twice as fast, right to a micrometre
    points, tri = (points-o).astype(np.float32), (tri-o).astype(np.float32)
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    n = np.cross(b-a, c-a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    out = np.empty(len(points))
    dot = lambda u, v: np.einsum('...i,...i->...', u, v)
    step = max(1, 20000//len(tri))                        # what fits the cache
    for i in range(0, len(points), step):
        p = points[i:i+step, None]
        A, B, C = a-p, b-p, c-p
        best, inside = np.inf, True
        for U, V in ((A, B), (B, C), (C, A)):            # edges, and on which side of each the point lies
            d = V-U
            k = np.clip(-dot(U, d)/np.maximum(dot(d, d), 1e-20), 0, 1)
            best = np.minimum(best, dot(U+k[..., None]*d, U+k[..., None]*d))
            inside = inside & (dot(np.cross(U, V), n) >= 0)
        best = np.where(inside, np.minimum(best, dot(A, n)**2), best)
        la, lb, lc = (np.sqrt(dot(k, k)) for k in (A, B, C))      # solid angle of all triangles: 4 pi inside, 0 outside
        turn = 2*np.arctan2(dot(A, np.cross(B, C)), la*lb*lc+dot(A, B)*lc+dot(B, C)*la+dot(C, A)*lb).sum(1)
        out[i:i+step] = np.where(np.abs(turn) > 2*np.pi, -1, 1)*np.sqrt(best.min(1))
    return out


FAR, BIG = .03, 3000                                     # m; triangles
TURN = quat_mat(np.array([.2, -.35, .13, .9])/np.linalg.norm([.2, -.35, .13, .9]))         # any odd direction, so that no ray runs along an edge


def nearby(points, tri):
    """signed_distance for a mesh of many triangles and points in one small place: distances to the triangles there, inside or outside from the crossings of one ray.
    The two agree to a micrometre; with 20000 triangles this one takes a tenth to a hundredth of the time."""
    lo, hi = points.min(0), points.max(0)
    p, q = points @ TURN, tri @ TURN
    column = q[np.all((q[..., :2].max(1) >= p[:, :2].min(0)) & (q[..., :2].min(1) <= p[:, :2].max(0)), axis=1) & (q[..., 2].max(1) >= p[:, 2].min())]
    wind = np.zeros(len(p), int)
    for i in range(0, len(p), 256):
        o = p[i:i+256, None]
        A, B, C = (column[None, :, k, :2]-o[..., :2] for k in range(3))
        u, v, w = (X[..., 0]*Y[..., 1]-X[..., 1]*Y[..., 0] for X, Y in ((B, C), (C, A), (A, B)))
        all_ = u+v+w
        hit = ((u > 0) & (v > 0) & (w > 0)) | ((u < 0) & (v < 0) & (w < 0))
        z = (u*column[None, :, 0, 2]+v*column[None, :, 1, 2]+w*column[None, :, 2, 2])/np.where(all_ == 0, 1, all_)
        wind[i:i+256] = (np.sign(all_)*(hit & (z > o[..., 2]))).sum(1)
    some = tri[np.all((tri.max(1) > lo-FAR) & (tri.min(1) < hi+FAR), axis=1)]
    d = np.abs(signed_distance(points, some)) if len(some) else np.full(len(points), np.inf)
    out = np.where(wind != 0, -1, 1)*d
    if (rest := d > FAR).any():
        out[rest] = signed_distance(points[rest], tri)
    return out


def close(points, tri, far, block=48):
    """signed_distance where it is under `far` (one number per point) or the point is inside; elsewhere just some number over `far`. For a few hundred points and more it takes a twentieth of the time:
    points that lie together are compared only with the triangles near them, and inside or outside comes from the crossings of one ray, as in `nearby`."""
    if len(points)*len(tri) < 20000:
        return signed_distance(points, tri)
    lo, hi = tri.min(1), tri.max(1)
    q = tri @ TURN
    qlo, qhi, top = q[..., :2].min(1), q[..., :2].max(1), q[..., 2].max(1)
    size = np.maximum(points.max(0)-points.min(0), 1e-9)
    cells = max(1, round((len(points)/block)**(1/3)*2))
    cell = np.minimum(((points-points.min(0))/size*cells).astype(int), cells-1)
    order = np.lexsort((cell[:, 2], cell[:, 1], cell[:, 0], far > 4*np.median(far)))
    out = np.empty(len(points))
    for i in range(0, len(points), block):
        k = order[i:i+block]
        p, r = points[k], far[k].max()
        o = p @ TURN
        c = q[((qhi >= o[:, :2].min(0)) & (qlo <= o[:, :2].max(0))).all(1) & (top >= o[:, 2].min())]
        A, B, C = (c[None, :, j, :2]-o[:, None, :2] for j in range(3))
        u, v, w = (X[..., 0]*Y[..., 1]-X[..., 1]*Y[..., 0] for X, Y in ((B, C), (C, A), (A, B)))
        all_ = u+v+w
        hit = ((u > 0) & (v > 0) & (w > 0)) | ((u < 0) & (v < 0) & (w < 0))
        z = (u*c[None, :, 0, 2]+v*c[None, :, 1, 2]+w*c[None, :, 2, 2])/np.where(all_ == 0, 1, all_)
        inside = (np.sign(all_)*(hit & (z > o[:, None, 2]))).sum(1) != 0
        some = tri[((hi > p.min(0)-r) & (lo < p.max(0)+r)).all(1)]
        d = np.abs(signed_distance(p, some)) if len(some) else np.full(len(p), np.inf)
        if (deep := inside & (d > r)).any():             # the nearest side may lie beyond what was looked at
            d[deep] = np.abs(signed_distance(p[deep], tri))
        out[k] = np.where(inside, -d, np.where(d > r, r+1e-3, d))
    return out


def deepest(tri, other, near, tol=.0002, most=300):
    """Smallest signed distance of the surface `tri` to the closed mesh `other`, if it is less than `near`, and where.
    Triangles are halved only as long as they could hold a smaller one, so a negative `near` (only cuts deeper than that) is quick."""
    lo, hi = other.min((0, 1))-near, other.max((0, 1))+near
    best, at = near, None
    while True:
        tri = tri[np.all((tri.max(1) > lo) & (tri.min(1) < hi), axis=1)]
        if not len(tri):
            return best, at
        mid = tri.mean(1)
        reach = np.linalg.norm(tri-mid[:, None], axis=2).max(1)
        d = close(mid, other, reach+max(near, 0)+1e-5)
        k = d.argmin()
        if d[k] < best:
            best, at = d[k], mid[k]
        could = d-reach                                  # the distance changes by no more than the way travelled
        keep = np.flatnonzero((could < best-tol) & (reach > tol))
        keep = keep[np.argsort(could[keep])[:most]]      # faces that lie on each other would never end
        tri = tri[keep]
        edge = np.linalg.norm(tri-np.roll(tri, -1, 1), axis=2).argmax(1)
        r = np.arange(len(tri))
        p, q, s = tri[r, edge], tri[r, (edge+1) % 3], tri[r, (edge+2) % 3]
        m = (p+q)/2
        tri = np.concatenate([np.stack([p, m, s], 1), np.stack([m, q, s], 1)])


def pairs(name, near=.005, of=()):
    """(clearance in m, part, moves, part, moves, place) for the closest parts of every two objects nearer than `near`, deepest first."""
    parts, found = scene_parts(name), {}
    box = [(p[3].min((0, 1)), p[3].max((0, 1))) for p in parts]
    for i, (a, an, am, at) in enumerate(parts):
        for j in range(i):
            b, bn, bm, bt = parts[j]
            if a == b or (of and a not in of and b not in of) or np.any(box[i][0] > box[j][1]+near) or np.any(box[j][0] > box[i][1]+near):
                continue
            for x, y in ((at, bt), (bt, at)):            # both ways: a thin wall inside a thick thing is deep in only one of them
                d, p = deepest(x, y, near)
                if p is not None and d < found.get((a, b), (near,))[0]:
                    found[a, b] = d, an, am, bn, bm, p
    return sorted(found.values(), key=lambda f: f[0])


def report(job):
    name, a = job
    try:
        found = pairs(name, (a.near if a.v else -a.deep)/1e3, a.of)
    except Exception as e:
        return False, f'{name}: {type(e).__name__}: {e}'
    lines = [f'    {"cut" if d < 0 else "gap"} {abs(d)*1e3:6.2f} mm  {an}{"*"*am}  {bn}{"*"*bm}  at {p[0]:.3f} {p[1]:.3f} {p[2]:.3f}'
             for d, an, am, bn, bm, p in found if a.v or d < -a.deep/1e3]
    bad = sum(f[0] < -a.deep/1e3 for f in found)
    return not bad, '\n'.join([f'{name}: '+(f'{bad} pairs cut into each other' if bad else 'clear')]+lines)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('-v', action='store_true'); a.add_argument('--of', nargs='+', default=[], metavar='OBJECT')
    a.add_argument('--deep', type=float, default=.5); a.add_argument('--near', type=float, default=5.); a.add_argument('-j', type=int, default=8, help='processes')
    a = a.parse_args()
    with ProcessPoolExecutor(min(a.j, len(a.sims))) as pool:
        good = True
        for ok, text in pool.map(report, [(n, a) for n in a.sims]):
            print(text, flush=True)
            good &= ok
    sys.exit(not good)
