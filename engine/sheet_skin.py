"""Round the exposed edges and corners of a sheet for rendering."""
import math

import numpy as np

from .mesh_geometry import _ico_sphere


SKIN = np.dtype([('node', 'i4'), ('side', 'f4'), ('aux', 'i4'), ('kind', 'i4'), ('u', 'f4'), ('v', 'f4')])


def sheet_tess(half, tol=3.5e-5):
    """(K_arc, sphere_sub) so rim/hinge cylinder and corner-sphere sagitta <= tol."""
    h = max(float(half), 1e-6)
    alpha = math.acos(max(-1.0, min(1.0, 1.0 - tol / h)))
    k = max(2, min(16, int(math.ceil(math.pi / (2.0 * max(alpha, 1e-4))))))
    sub = max(1, min(6, int(math.ceil(math.radians(44.5) / max(alpha, 1e-4))))) if h > tol else 1
    return k, sub


def _arc_prism(a, b, p_a, p_b, fn, out, vals, rest_phis, kind, aux, r_rest):
    """Closed 4*K triangle circular-arc wedge along edge a->b."""
    k = len(vals) - 1
    c, s = np.cos(rest_phis), np.sin(rest_phis)
    dirs = c[:, None] * fn + s[:, None] * out
    A = p_a + dirs * r_rest
    B = p_b + dirs * r_rest
    sk = np.zeros((4 * k, 3), SKIN)
    pos = np.empty((4 * k, 3, 3), np.float32)
    idx = 0
    # K curved quads (u=0 -> smooth radial normals)
    m = np.arange(k)
    sk['node'][idx:idx + k] = [a, a, b]
    sk['side'][idx:idx + k] = np.stack([vals[m], vals[m + 1], vals[m + 1]], 1)
    pos[idx:idx + k] = np.stack([A[m], A[m + 1], B[m + 1]], 1)
    idx += k
    sk['node'][idx:idx + k] = [a, b, b]
    sk['side'][idx:idx + k] = np.stack([vals[m], vals[m + 1], vals[m]], 1)
    pos[idx:idx + k] = np.stack([A[m], B[m + 1], B[m]], 1)
    idx += k
    # Back closing chord quad (u=1 -> flat normal, buried inside prisms)
    sk['node'][idx] = [a, a, b]; sk['side'][idx] = [vals[k], vals[0], vals[0]]; sk['u'][idx] = 1.0
    pos[idx] = [A[k], A[0], B[0]]; idx += 1
    sk['node'][idx] = [a, b, b]; sk['side'][idx] = [vals[k], vals[0], vals[k]]; sk['u'][idx] = 1.0
    pos[idx] = [A[k], B[0], B[k]]; idx += 1
    # End caps at a and b (u=1 -> flat normal)
    mc = np.arange(1, k)
    sk['node'][idx:idx + k - 1] = a
    sk['side'][idx:idx + k - 1] = np.stack([np.full(k - 1, vals[0]), vals[mc + 1], vals[mc]], 1)
    sk['u'][idx:idx + k - 1] = 1.0
    pos[idx:idx + k - 1] = np.stack([np.broadcast_to(A[0], (k - 1, 3)), A[mc + 1], A[mc]], 1)
    idx += k - 1
    sk['node'][idx:idx + k - 1] = b
    sk['side'][idx:idx + k - 1] = np.stack([np.full(k - 1, vals[0]), vals[mc], vals[mc + 1]], 1)
    sk['u'][idx:idx + k - 1] = 1.0
    pos[idx:idx + k - 1] = np.stack([np.broadcast_to(B[0], (k - 1, 3)), B[mc], B[mc + 1]], 1)
    sk['aux'] = aux
    sk['kind'] = kind
    return sk, pos


def film_skin(p, tri, half, part):
    """Join the two smooth faces at the open edges only. No internal walls to catch the light."""
    edges = {(a, b): i for i, face in enumerate(tri.tolist()) for a, b in zip(face, face[1:]+face[:1])}
    rim = [(a, b, i) for (a, b), i in edges.items() if (b, a) not in edges]
    skin = np.zeros((2*len(tri)+2*len(rim), 3), SKIN)
    skin['node'][:2*len(tri)] = np.vstack([tri, tri[:, ::-1]])
    skin['side'][:len(tri)] = 1
    skin['side'][len(tri):2*len(tri)] = -1
    owner = list(range(len(tri)))*2
    for j, (a, b, i) in enumerate(rim):
        side = skin[2*(len(tri)+j):2*(len(tri)+j+1)]
        side['node'] = [[b, a, a], [b, a, b]]
        side['side'] = [[2, 2, -2], [2, -2, -2]]   # kind 0, flat rim
        owner.extend([i, i])
    normals = np.zeros_like(p)
    a, b, c = p[tri].transpose(1, 0, 2)
    np.add.at(normals, tri, np.cross(b-a, c-a)[:, None])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
    nodes = skin['node']
    pos = p[nodes]+normals[nodes]*np.sign(skin['side'][..., None])*half
    return skin, pos, np.full(len(skin), part), np.asarray(owner)


def minkowski_skin(p3, tri, hinge, half, part_base):
    """Exact closed Minkowski-sum skin (prisms + rim half-cylinders + hinge fillets + corner/rim spheres)."""
    p3 = np.asarray(p3, float)
    nt = len(tri)
    k_arc, sub = sheet_tess(half)
    r_rest = max(float(half), 5e-4)
    a0, a1, a2 = p3[tri[:, 0]], p3[tri[:, 1]], p3[tri[:, 2]]
    fn = np.cross(a1 - a0, a2 - a0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)

    skins, poses, parts, owners = [], [], [], []
    pid = part_base

    # 1. Top faces [0:nt], bottom faces [nt:2*nt], then 6*nt prism side walls (same part_id per triangle)
    top_sk = np.zeros((nt, 3), SKIN)
    top_sk['node'] = tri; top_sk['side'] = 1.0; top_sk['aux'] = np.arange(nt)[:, None]; top_sk['kind'] = 1
    top_pos = (p3[tri] + fn[:, None, :] * r_rest).astype(np.float32)

    bot_sk = np.zeros((nt, 3), SKIN)
    bot_sk['node'] = tri[:, ::-1]; bot_sk['side'] = -1.0; bot_sk['aux'] = np.arange(nt)[:, None]; bot_sk['kind'] = 1
    bot_pos = (p3[tri[:, ::-1]] - fn[:, None, :] * r_rest).astype(np.float32)

    side_sk = np.zeros((6 * nt, 3), SKIN)
    side_pos = np.empty((6 * nt, 3, 3), np.float32)
    tp = p3[tri] + fn[:, None, :] * r_rest
    bp = p3[tri] - fn[:, None, :] * r_rest
    for ek in range(3):
        ej = (ek + 1) % 3
        u, v = tri[:, ek], tri[:, ej]
        i0, i1 = 2 * ek * nt, (2 * ek + 1) * nt
        side_sk['node'][i0:i0 + nt] = np.stack([u, u, v], 1)
        side_sk['side'][i0:i0 + nt] = [1.0, -1.0, -1.0]
        side_sk['aux'][i0:i0 + nt] = np.arange(nt)[:, None]
        side_sk['kind'][i0:i0 + nt] = 1
        side_pos[i0:i0 + nt] = np.stack([tp[:, ek], bp[:, ek], bp[:, ej]], 1)
        side_sk['node'][i1:i1 + nt] = np.stack([u, v, v], 1)
        side_sk['side'][i1:i1 + nt] = [1.0, -1.0, 1.0]
        side_sk['aux'][i1:i1 + nt] = np.arange(nt)[:, None]
        side_sk['kind'][i1:i1 + nt] = 1
        side_pos[i1:i1 + nt] = np.stack([tp[:, ek], bp[:, ej], tp[:, ej]], 1)

    tri_pids = np.arange(pid, pid + nt, dtype=np.int32)
    pid += nt
    skins += [top_sk, bot_sk, side_sk]
    poses += [top_pos, bot_pos, side_pos]
    parts += [tri_pids, tri_pids, np.tile(tri_pids, 6)]
    owners += [np.arange(nt), np.arange(nt), np.tile(np.arange(nt), 6)]

    # Build directed-edge lookup for open rim edges + first incident triangle per vertex
    dir_edges = {}
    v_tri = np.zeros(len(p3), int)
    for ti, f in enumerate(tri.tolist()):
        for ek in range(3):
            v_tri[f[ek]] = ti
            dir_edges[(f[ek], f[(ek + 1) % 3])] = (ti, ek)

    rim_edges = [(a, b, ti, ek) for (a, b), (ti, ek) in dir_edges.items() if (b, a) not in dir_edges]
    phis = np.linspace(0.0, np.pi, k_arc + 1, dtype=np.float32)

    # 2. Open rim half-cylinders (kind = 2)
    for a, b, ti, ek in rim_edges:
        e_dir = p3[b] - p3[a]
        e_dir /= max(float(np.linalg.norm(e_dir)), 1e-30)
        out = np.cross(e_dir, fn[ti])
        sk, ps = _arc_prism(a, b, p3[a], p3[b], fn[ti], out, phis, phis, 2, 4 * ti + ek, r_rest)
        skins.append(sk); poses.append(ps)
        parts.append(np.full(len(sk), pid, np.int32)); owners.append(np.full(len(sk), ti, int))
        pid += 1

    # 3. Interior hinge fillets (kind = 3)
    us = np.linspace(0.0, 1.0, k_arc + 1, dtype=np.float32)
    for hi in range(len(hinge)):
        a, b = int(hinge[hi]['v'][0]), int(hinge[hi]['v'][1])
        ti0 = int(hinge[hi]['tri'][0]) >> 2
        e_dir = p3[b] - p3[a]
        e_dir /= max(float(np.linalg.norm(e_dir)), 1e-30)
        out0 = np.cross(e_dir, fn[ti0])
        sk, ps = _arc_prism(a, b, p3[a], p3[b], fn[ti0], out0, us, phis, 3, hi, r_rest)
        skins.append(sk); poses.append(ps)
        parts.append(np.full(len(sk), pid, np.int32)); owners.append(np.full(len(sk), ti0, int))
        pid += 1

    # 4. Geodesic vertex spheres at rim vertices + non-flat corner vertices (kind = 4)
    rim_v = {v for a, b, _, _ in rim_edges for v in (a, b)}
    ang_sum = np.zeros(len(p3), float)
    for f in tri:
        for ek in range(3):
            u, v, w = p3[f[ek]], p3[f[(ek + 1) % 3]], p3[f[(ek + 2) % 3]]
            d1, d2 = v - u, w - u
            ang_sum[f[ek]] += math.acos(max(-1.0, min(1.0, float(d1 @ d2) / max(float(np.linalg.norm(d1) * np.linalg.norm(d2)), 1e-30))))
    corner_v = {i for i in range(len(p3)) if i not in rim_v and abs(2.0 * math.pi - ang_sum[i]) > 0.05}
    sph_verts = sorted(rim_v | corner_v)
    if sph_verts:
        sph = _ico_sphere(sub)  # (M, 3, 3)
        m = len(sph)
        nv = len(sph_verts)
        sv = np.asarray(sph_verts, np.int32)
        sk = np.zeros((nv, m, 3), SKIN)
        sk['node'] = sv[:, None, None]
        sk['side'] = sph[None, ..., 0]
        sk['u'] = sph[None, ..., 1]
        sk['v'] = sph[None, ..., 2]
        sk['aux'] = -2
        sk['kind'] = 4
        ps = (p3[sv][:, None, None, :] + sph[None, ...] * r_rest).astype(np.float32)
        skins.append(sk.reshape(-1, 3))
        poses.append(ps.reshape(-1, 3, 3))
        parts.append(np.repeat(np.arange(pid, pid + nv, dtype=np.int32), m))
        owners.append(np.repeat(v_tri[sv], m))
        pid += nv

    return np.concatenate(skins), np.concatenate(poses), np.concatenate(parts), np.concatenate(owners)


def pile(size=.064, n=512, loops=1.6e-3):
    """A square of terry, `size` wide, that can be laid side by side: loops of yarn, dark between them. Mean 1 in light, so the sheet keeps its colour; as a picture, and what it was divided by."""
    r, k = np.random.default_rng(3), round(size/loops)
    at = (np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing='ij'), -1).reshape(-1, 2)+.5+r.uniform(-.38, .38, (k*k, 2)))*n/k
    turn, high = r.uniform(0, np.pi, k*k), r.uniform(.75, 1, k*k)
    h, w = np.zeros((n, n)), int(1.3*n/k)
    y, x = np.mgrid[-w:w+1, -w:w+1]
    for (a, b), t, top in zip(at, turn, high):
        u, v = np.floor(a), np.floor(b)
        p, q = y+u-a, x+v-b
        along, across = (p*np.cos(t)+q*np.sin(t))/(.95*n/k), (q*np.cos(t)-p*np.sin(t))/(.55*n/k)      # a loop is a short thick bow
        i = np.ix_((y[:, 0]+int(u)) % n, (x[0]+int(v)) % n)
        h[i] = np.maximum(h[i], top*np.sqrt(np.maximum(0, 1-along**2-across**2)))
    light = .55+.45*h**.7+r.normal(0, .02, (n, n))
    light = np.clip(light, .05, 1)
    return np.repeat(np.rint(255*light**(1/2.2)).astype(np.uint8)[..., None], 3, 2), light.mean()
