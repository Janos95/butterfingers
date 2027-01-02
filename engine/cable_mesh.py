"""Discretize cable paths and build the capsule mesh used for drawing."""
import math

import numpy as np

from .mesh_geometry import _ico_sphere, quat_mat


PITCH = .01                                              # node spacing of the straight cable mesh, as in engine/cuda/cable.h


def cable_nodes(c, bodies):
    """Nodes along the given points, and the bodies that hold them."""
    P = np.asarray(c['points'], float)
    ends = {}
    for end in ('start', 'end'):                         # fixed ends: the first two nodes lie inside the body, along `dir`
        if end in c:
            k = next(i for i, b in enumerate(bodies) if b['name'] == c[end]['to'])
            b = bodies[k]
            r, t = quat_mat(b['pose'][3:]), np.array(b['pose'][:3])
            ends[end] = k, r, t, r @ np.asarray(c[end]['at'], float)+t, r @ (np.asarray(c[end]['dir'], float)/np.linalg.norm(c[end]['dir']))
    step = c.get('step', .0075)
    if 'start' in ends:
        P = np.vstack([ends['start'][3], P])
    if 'end' in ends:
        P = np.vstack([P, ends['end'][3]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    profile = 'profile' in c
    if profile:
        table = np.asarray(c['profile'], float)
        a, radius, density, bend, pitch = table.T
        if (not np.isfinite(table).all() or a[0] != 0 or a[-1] >= s[-1] or
                np.any(np.diff(a) <= 0) or np.any(table[:,1:] <= 0)):
            raise ValueError('Cable profile needs increasing distances from zero inside the cable and positive properties')
        # Include each change of section exactly. The last section continues to the end.
        arc = np.r_[np.concatenate([np.linspace(u,v,max(1,round((v-u)/h)),endpoint=False)
                                    for u,v,h in zip(a,np.r_[a[1:],s[-1]],pitch)]), s[-1]]
    else:
        arc = np.linspace(0, s[-1], max(2, round(s[-1]/step))+1)
    x = np.stack([np.interp(arc, s, P[:, k]) for k in range(3)], 1)
    L = np.linalg.norm(np.diff(x, axis=0), axis=1)
    if profile:
        arc = np.pad(arc, (int('start' in ends), int('end' in ends)), mode='edge')
        r, rho, EI = [np.interp(arc, a, field) for field in (radius, density, bend)]
        EI = EI[1:-1]
    else:
        r, rho, EI = np.full(len(x)+len(ends), c['radius']), c['density'], c['EI']
    glue = np.full(len(x), -1)
    if 'start' in ends:
        if profile: step = L[0]
        x, L, glue = np.vstack([ends['start'][3]-step*ends['start'][4], x]), np.r_[step, L], np.r_[ends['start'][0], glue]
        glue[1] = ends['start'][0]
    if 'end' in ends:
        if profile: step = L[-1]
        x, L, glue = np.vstack([x, ends['end'][3]-step*ends['end'][4]]), np.r_[L, step], np.r_[glue, ends['end'][0]]
        glue[-2] = ends['end'][0]
    at = np.zeros_like(x)
    for i, k in enumerate(glue):
        if k >= 0:
            at[i] = quat_mat(bodies[k]['pose'][3:]).T @ (x[i]-bodies[k]['pose'][:3])
    own = np.full(len(x), -1)                            # near its end a cable does not touch the body it comes out of
    if 'start' in ends:
        own[:2+c.get('clear', 2)] = ends['start'][0]
    if 'end' in ends:
        own[-2-c.get('clear', 2):] = ends['end'][0]
    mass = np.convolve(np.r_[0, L, 0], [.5, .5], 'valid')*rho      # density in kg/m
    stiff = np.zeros(len(x))
    stiff[1:-1] = EI/((L[1:]+L[:-1])/2)**3
    for end, i in (('start', 1), ('end', -2)):           # half a cell bends at a clamp, so it is twice as stiff
        if end in ends:
            stiff[i] *= 2
    return dict(x=x.tolist(), glue=glue.tolist(), at=at.tolist(), own=own.tolist(),
                node=np.stack([mass, r, np.r_[L, 0], stiff], 1).tolist())


def cable_tess(r):
    """(sides, sphere_sub) so cylinder + node-sphere sagitta is <= 0.035 mm for every cord radius."""
    tol = 3.5e-5
    alpha = math.acos(max(-1.0, min(1.0, 1.0 - tol / max(float(r), 1e-5))))
    sides = max(20, min(56, int(math.ceil(math.pi / max(alpha, 1e-4)))))
    if sides % 2:
        sides += 1
    sub = max(3, min(8, int(math.ceil(math.radians(44.5) / max(alpha, 1e-4)))))
    return sides, sub


def tube(first, n, r, sides=None, sub=None, ridge=0., lengths=None):
    """Capsule chain for a scalar radius, continuous rings for a sampled profile. See cable.cu."""
    auto_sides, auto_sub = cable_tess(np.max(r))
    sides = auto_sides if sides is None else sides
    sph_sub = auto_sub if sub is None else sub
    a = 2 * np.pi * np.arange(sides) / sides
    ca, sa = np.cos(a), np.sin(a)
    j = np.arange(sides)
    k = (j + 1) % sides

    P, N, U = [], [], []
    # 1. Straight cylinders for each segment seg = 0 .. n-2 (s in [i+0.1, i+0.9] -> t in [0, 1])
    smooth = np.ndim(r) > 0
    seg_steps = 4 if smooth else 3 if ridge > 0 else 1
    u_vals = np.linspace(0.0, 1.0, seg_steps + 1)
    s_off = 0.1 + 0.8 * u_vals
    rads = (r[:-1,None] + np.diff(r)[:,None]*u_vals if smooth else
            (r - ridge * (np.arange(seg_steps + 1) % 2))[None,:])
    seg_idx = np.arange(n - 1)
    # Build per-segment rings: shape (n-1, seg_steps+1, sides, 3)
    s_grid = (first + seg_idx[:, None] + s_off[None, :]) * PITCH
    ring = np.empty((n - 1, seg_steps + 1, sides, 3), float)
    ring[..., 0] = s_grid[..., None]
    ring[..., 1] = rads[...,None] * ca[None, None, :]
    ring[..., 2] = rads[...,None] * sa[None, None, :]
    nr = np.broadcast_to(np.stack([0 * a, ca, sa], 1), ring.shape)
    st = np.arange(seg_steps)
    # Vectorized quads across (seg, st, j)
    r00 = ring[:, st][:, :, j]
    r10 = ring[:, st + 1][:, :, j]
    r11 = ring[:, st + 1][:, :, k]
    r01 = ring[:, st][:, :, k]
    n00 = nr[:, st][:, :, j]
    n10 = nr[:, st + 1][:, :, j]
    n11 = nr[:, st + 1][:, :, k]
    n01 = nr[:, st][:, :, k]
    cyl_p = np.stack([r00, r10, r11, r00, r11, r01], axis=3).reshape(-1, 3, 3)[:, ::-1]
    cyl_n = np.stack([n00, n10, n11, n00, n11, n01], axis=3).reshape(-1, 3, 3)[:, ::-1]
    cyl_u = np.stack([cyl_p[..., 0] / PITCH * .0075 / .02, np.arctan2(cyl_p[..., 2], cyl_p[..., 1]) / (2 * np.pi)], 2)
    if lengths is not None:
        # Longitudinal texture repeats in metres. Unwrap each individual
        # triangle across the seam rather than stretching it around the tube.
        at = np.r_[0., np.cumsum(lengths)]
        rings = (seg_idx[:, None] + s_off).ravel()
        arc = (at[:-1, None] + lengths[:, None] * u_vals).ravel()
        cyl_u[..., 0] = np.interp(cyl_p[..., 0]/PITCH - first, rings, arc)
        v = cyl_u[..., 1]
        v += (np.ptp(v, axis=1)[:, None] > .5) & (v < 0)
    P.append(cyl_p); N.append(cyl_n); U.append(cyl_u)

    # Close each segment cylinder with flat end caps (hidden inside the node spheres at runtime)
    c0 = np.zeros((n - 1, sides, 3), float); c0[..., 0] = s_grid[:, 0, None]
    c1 = np.zeros((n - 1, sides, 3), float); c1[..., 0] = s_grid[:, -1, None]
    cap0 = np.stack([c0, ring[:, 0, k], ring[:, 0, j]], axis=2).reshape(-1, 3, 3)
    cap1 = np.stack([c1, ring[:, -1, j], ring[:, -1, k]], axis=2).reshape(-1, 3, 3)
    cap0_n = np.broadcast_to(np.array([-1., 0., 0.]), cap0.shape)
    cap1_n = np.broadcast_to(np.array([1., 0., 0.]), cap1.shape)
    cap_u = np.zeros((len(cap0), 3, 2), float)
    P += [cap0, cap1]; N += [cap0_n, cap1_n]; U += [cap_u, cap_u]

    # 2. Geodesic spheres at every node node_i = first .. first+n-1 (s = -(node_i + 1) +- 0.05)
    sph = _ico_sphere(sph_sub)  # (M, 3, 3) unit outward dirs
    nodes = np.arange(first, first + n)
    if smooth:                          # adjacent rings meet, only the ends need caps
        nodes, r = nodes[[0,-1]], r[[0,-1],None,None]
        if lengths is not None: at = at[[0,-1]]
    sph_p = np.empty((len(nodes), len(sph), 3, 3), float)
    sph_p[..., 0] = -(nodes[:, None, None] + 1.0) * PITCH + (0.05 * PITCH) * sph[None, ..., 0]
    sph_p[..., 1] = r * sph[None, ..., 1]
    sph_p[..., 2] = r * sph[None, ..., 2]
    sph_n = np.broadcast_to(sph[None, ...], sph_p.shape)
    sph_p = sph_p.reshape(-1, 3, 3)
    sph_n = sph_n.reshape(-1, 3, 3)
    sph_u = np.stack([np.arctan2(sph_n[..., 2], sph_n[..., 1]) / (2 * np.pi), np.arcsin(np.clip(sph_n[..., 0], -1.0, 1.0)) / np.pi + 0.5], 2)
    if lengths is not None:
        sph_u[..., 0] = np.repeat(at, len(sph))[:, None]
    P.append(sph_p); N.append(sph_n); U.append(sph_u)

    return np.concatenate(P), np.concatenate(N), np.concatenate(U)
