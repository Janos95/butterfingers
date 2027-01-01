"""Rigid transforms, triangle topology and mass properties."""
import math

import numpy as np


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def weld(pos, eps=2e-6):
    """Shared vertices and triangle indices. Shading splits do not matter for contact."""
    key = np.rint(pos.reshape(-1, 3)/eps).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return pos.reshape(-1, 3)[first], inv.reshape(-1, 3)


def closed(tri):
    """Every directed edge must be matched by its reverse."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    k = tri.max()+1
    a, b = np.sort(e[:, 0]*k+e[:, 1]), np.sort(e[:, 1]*k+e[:, 0])
    return np.array_equal(a, b)


def mass_properties(pos, dense=1.):
    """Volume, centroid and unit-density inertia about the centroid. dense: how heavy the closed part of each triangle is; then the first is a mass."""
    a, b, c = pos[:, 0], pos[:, 1], pos[:, 2]
    d = np.einsum('ij,ij->i', a, np.cross(b, c))*dense
    vol = d.sum()/6
    com = ((a+b+c)*d[:, None]).sum(0)/24/vol
    s = a+b+c
    cov = sum(np.einsum('i,ij,ik->jk', d, x, x) for x in (a, b, c))+np.einsum('i,ij,ik->jk', d, s, s)
    cov = cov/120-vol*np.outer(com, com)
    return vol, com, np.eye(3)*np.trace(cov)-cov


def mat_quat(m):
    """Rotation matrix to xyzw."""
    q = np.array([1+m[0, 0]-m[1, 1]-m[2, 2], 1-m[0, 0]+m[1, 1]-m[2, 2], 1-m[0, 0]-m[1, 1]+m[2, 2], 1+np.trace(m)])
    i = int(np.argmax(q))
    v = [np.array([q[0], m[0, 1]+m[1, 0], m[0, 2]+m[2, 0], m[2, 1]-m[1, 2]]), np.array([m[0, 1]+m[1, 0], q[1], m[1, 2]+m[2, 1], m[0, 2]-m[2, 0]]),
         np.array([m[0, 2]+m[2, 0], m[1, 2]+m[2, 1], q[2], m[1, 0]-m[0, 1]]), np.array([m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1], q[3]])][i]
    return v/np.linalg.norm(v)


def frame(ob):
    """Rotation and position of an object: `quat` (xyzw) or `yaw` in degrees, and `at`."""
    if 'quat' in ob:
        q = np.asarray(ob['quat'], float)
        return quat_mat(q/np.linalg.norm(q)), np.asarray(ob['at'], float)
    a = np.radians(ob.get('yaw', 0))
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.asarray(ob['at'], float)


_SPHERE_CACHE = {}


def _ico_sphere(sub):
    """Outward-CCW unit geodesic sphere triangles (20 * sub^2, 3, 3), cached."""
    if sub in _SPHERE_CACHE:
        return _SPHERE_CACHE[sub]
    g = (1.0 + math.sqrt(5.0)) / 2.0
    v = np.array([
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0),
        (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
        (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1),
    ], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    faces = (
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    )
    tris = []
    for a, b, c in faces:
        va, vb, vc = v[a], v[b], v[c]
        grid = {}
        for i in range(sub + 1):
            for j in range(sub + 1 - i):
                p = (sub - i - j) * va + i * vb + j * vc
                grid[(i, j)] = p / np.linalg.norm(p)
        for i in range(sub):
            for j in range(sub - i):
                tris.append((grid[(i, j)], grid[(i + 1, j)], grid[(i, j + 1)]))
                if i + j < sub - 1:
                    tris.append((grid[(i + 1, j)], grid[(i + 1, j + 1)], grid[(i, j + 1)]))
    out = np.asarray(tris, float)
    # Guarantee outward CCW orientation
    cen = out.mean(axis=1)
    nrm = np.cross(out[:, 1] - out[:, 0], out[:, 2] - out[:, 0])
    flip = (nrm * cen).sum(axis=1) < 0
    out[flip] = out[flip, ::-1]
    _SPHERE_CACHE[sub] = out
    return out


def subdivide(tri, limit, clip=None, rounds=None):
    """Halve the longest edge of every triangle wider than `limit` until none remain."""
    t, done = tri, []
    for _ in range(rounds) if rounds is not None else iter(int, 1):
        if clip is not None:
            lo, hi = clip
            t = t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)]
        side = np.linalg.norm(t-np.roll(t, -1, 1), axis=2)
        i, big = side.argmax(1), side.max(1) > limit
        done.append(t[~big])
        if not big.any():
            break
        r = t[big][np.arange(big.sum())[:, None], (i[big, None]+np.arange(3)) % 3]
        m = (r[:, :1]+r[:, 1:2])/2
        t = np.concatenate([np.concatenate([r[:, :1], m, r[:, 2:]], 1), np.concatenate([m, r[:, 1:]], 1)])
    else:
        done.append(t)
    return np.concatenate(done) if done else tri[:0]
