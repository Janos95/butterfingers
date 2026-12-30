"""Place individual grains and prepare their contact shapes.

    scene['grains'] = [dict(name='peas', grain='chickpea', n=200, box=((-.1, -.1, .02), (.1, .1, .1)))]

They start one beside the other in a box, turned at random (seed=0), and fall; or where start=(n x 3, or n x 7 with how they are turned: x y z w) says. settled() below gives such a start.
What a grain is, stands in GRAINS (engine/materials.py), or the scene says it itself: grain=dict(core=[points], r=, mass= or density=, mu=, colour=). Another size: size=1.1. All grains of one line are alike.
"""
import ctypes as C
import functools

import numpy as np
from scipy.spatial import ConvexHull

from engine.compile import mass_properties, mat_quat, quat_mat
from engine.materials import GRAINS

CORE, FACES, EDGES, SHAPES, MOST = 12, 20, 30, 4, 400    # as in loose.h
SHAPE = np.dtype([('n', 'i4'), ('nf', 'i4'), ('ne', 'i4'), ('body', 'i4'), *[(k, 'f4') for k in 'r bound mass mu roll back firm'.split()], ('I', 'f4', 3), ('p', 'f4', (CORE, 3)), ('up', 'f4', (FACES, 3)),
                  ('in0', 'f4', (EDGES, 3)), ('in1', 'f4', (EDGES, 3)), ('f', 'u1', (FACES, 3)), ('e', 'u1', (EDGES, 2))])
GRAIN = np.dtype([('x', 'f8', 3), ('q', 'f4', 4), ('v', 'f4', 3), ('w', 'f4', 3)])


@functools.cache
def sphere(times):
    """Directions all around, about even."""
    g = (1+5**.5)/2
    p = np.array([v for a in (-1, 1) for b in (-g, g) for v in ((0, a, b), (a, b, 0), (b, 0, a))])
    p /= np.linalg.norm(p, axis=1)[:, None]
    for _ in range(times):
        t = p[ConvexHull(p).simplices]
        p = np.unique(np.concatenate([p, *(t[:, i]+t[:, i-1] for i in range(3))]).round(12), axis=0)
        p = np.unique((p/np.linalg.norm(p, axis=1)[:, None]).round(12), axis=0)
    return p


def around(points):
    """The triangles of the hull of these points, counter-clockwise from outside."""
    h = ConvexHull(points)
    t = points[h.simplices]
    out = (np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])*h.equations[:, :3]).sum(1) > 0
    return np.where(out[:, None], h.simplices, h.simplices[:, ::-1])


def skin(core, r, times=3):
    """The mesh of a core with a round skin: the picture's, its corners exactly where the engine has the surface. Triangles (n x 3 x 3), normals of their corners."""
    d = sphere(times)
    far = core @ d.T
    p = np.concatenate([core[k]+r*d[far[k] > far.max(0)-1e-9] for k in range(len(core))])         # where several points of the core reach equally far, all of them
    n = np.concatenate([d[far[k] > far.max(0)-1e-9] for k in range(len(core))])
    p, first = np.unique(p.round(9), axis=0, return_index=True)
    t = around(p)
    return p[t], n[first][t]


def about(grain):
    """By its name in GRAINS, or a dict of one's own like those there."""
    return {'roll': 2e-5, 'back': .3, 'firm': 2e4, 'rough': .6, **grain} if isinstance(grain, dict) else GRAINS[grain]


def piece(name, size=1.):
    """(the row for the engine, triangles, normals) of a kind of grain."""
    m = about(name)
    core, r = np.atleast_2d(np.array(m['core'], float))*size, m['r']*size
    tri, nrm = skin(core, r)
    volume, com, inertia = mass_properties(tri)[:3]
    _, turn = np.linalg.eigh(inertia)
    turn = np.eye(3) if np.abs(inertia-np.diag(np.diag(inertia))).max() < 1e-6*np.trace(inertia) else turn*np.sign(np.linalg.det(turn))
    core, tri, nrm = (core-com) @ turn, (tri-com) @ turn, nrm @ turn
    mass = m['mass']*size**3 if 'mass' in m else volume*m['density']
    s = np.zeros((), SHAPE)
    s['n'], s['r'], s['bound'], s['mass'], s['I'], s['p'][:len(core)] = len(core), r, np.linalg.norm(core, axis=1).max()+r, mass, np.diag(turn.T @ inertia @ turn)*mass/volume, core
    for k in ('mu', 'back', 'firm'):
        s[k] = m[k]
    s['roll'] = m['roll']*size
    if len(core) > 2:
        f = around(core)
        up = np.cross(core[f[:, 1]]-core[f[:, 0]], core[f[:, 2]]-core[f[:, 0]])
        up /= np.linalg.norm(up, axis=1)[:, None]
        at = {(int(t[i]), int(t[(i+1) % 3])): k for k, t in enumerate(f) for i in range(3)}
        edges = [(a, b) for a, b in at if a < b and up[at[a, b]] @ up[at[b, a]] < .9999]
        assert len(core) <= CORE and len(f) <= FACES and len(edges) <= EDGES, name
        s['nf'], s['ne'], s['f'][:len(f)], s['up'][:len(f)], s['e'][:len(edges)] = len(f), len(edges), f, up, edges
        for k, (a, b) in enumerate(edges):
            along = core[b]-core[a]
            for q, i in (('in0', at[a, b]), ('in1', at[b, a])):
                x = np.cross(up[i], along)
                s[q][k] = x/np.linalg.norm(x)*np.sign(x @ (core[f[i]].mean(0)-core[a]))
    return s, tri, nrm


def scattered(n, box, wide, seed=0):
    """n places in a box, no two closer than `wide`, and how each is turned."""
    lo, hi = np.array(box, float)
    k = np.maximum(np.floor((hi-lo)/wide), 1).astype(int)
    at = np.stack(np.meshgrid(*map(np.arange, k), indexing='ij'), -1).reshape(-1, 3)
    at = at[np.argsort(at[:, 2], kind='stable')][:n]     # from below
    if len(at) < n:
        raise ValueError(f'only {len(at)} of {n} grains find room in the box')
    rng = np.random.default_rng(seed)
    step = (hi-lo)/k
    q = rng.normal(size=(n, 4))
    return np.concatenate([lo+(at+.5)*step+rng.uniform(-.5, .5, (n, 3))*np.maximum(step-wide, 0), q/np.linalg.norm(q, axis=1)[:, None]], 1)


class Loose:
    """All grains of a scene. Their shapes are bodies that nothing touches, drawn once for every grain."""
    def __init__(self, scene, a, bodies, mats):
        """Adds the meshes of the shapes to the triangles `a` of the scene, and their bodies; `mats` with its materials is then self.mats."""
        self.names, self.parts, self.shapes, kind, start, new = [], [], [], [], [], {k: [] for k in a}
        for i, x in enumerate(scene):
            s, tri, nrm = piece(x['grain'], x.get('size', 1.))
            at = np.asarray(x['start'], float) if 'start' in x else scattered(x['n'], x['box'], 2.02*float(s['bound']), x.get('seed', 0))
            if at.shape[1] == 3:
                at = np.concatenate([at, np.tile([0, 0, 0, 1.], (len(at), 1))], 1)
            m, n = about(x['grain']), len(tri)
            s['body'] = len(bodies)
            new['pos'].append(tri); new['nrm'].append(nrm); new['uv'].append(np.zeros((n, 3, 2))); new['mat'].append(np.full(n, len(mats)))
            new['body'].append(np.full(n, len(bodies))); new['part'].append(np.full(n, a['part'].max()+1+i))
            mats = np.concatenate([mats, np.array([[*x.get('colour', m['colour']), x.get('rough', m['rough']), 0, 0, 0, 0, -1]], np.float32)])
            bodies.append(dict(name=x['name'], kind='cable', pose=[*map(float, at[0])]))
            self.names.append(x['name']); self.parts.append(slice(len(kind), len(kind)+len(at))); self.shapes.append(s)
            kind += [i]*len(at); start.append(at)
        for k in a:
            a[k] = np.ascontiguousarray(np.concatenate([a[k], np.concatenate(new[k]).reshape(-1, *a[k].shape[1:]).astype(a[k].dtype)]))
        self.kind, self.start, self.mats = np.array(kind, np.int32), np.concatenate(start), mats
        if len(self.shapes) > SHAPES or len(kind) > MOST:
            raise ValueError(f'{len(self.shapes)} kinds and {len(kind)} grains: the engine takes {SHAPES} and {MOST}')

    def make(self, e, grip):
        """After the engine knows its bodies."""
        self.e, lib, ptr = e, e.lib, lambda x: x.ctypes.data_as(C.c_void_p)
        shapes, grains = np.array(self.shapes, SHAPE), np.zeros(len(self.start), GRAIN)
        shapes['mu'] *= grip
        grains['x'], grains['q'] = self.start[:, :3], self.start[:, 3:]
        lib.mesh_loose.argtypes, lib.mesh_loose_state.argtypes = [C.c_void_p]*5, [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
        e.check(lib.mesh_loose(e.h, ptr(np.array([len(shapes), len(grains)], np.int32)), ptr(shapes), ptr(self.kind), ptr(grains)))

    def reset(self, env=-1):
        self.e.check(self.e.lib.mesh_loose_state(self.e.h, env, 2, None, None))

    def get(self, env=0):
        """Everything one copy has: put it back with `set`, into any copy."""
        n = C.c_longlong()
        self.e.check(self.e.lib.mesh_loose_state(self.e.h, env, 0, None, C.byref(n)))
        x = np.empty(n.value, np.uint8)
        self.e.check(self.e.lib.mesh_loose_state(self.e.h, env, 0, x.ctypes.data_as(C.c_void_p), C.byref(n)))
        return x

    def set(self, env, x):
        self.e.check(self.e.lib.mesh_loose_state(self.e.h, env, 1, x.ctypes.data_as(C.c_void_p), C.byref(C.c_longlong())))

    def carry(self, which, r, t):
        """These grains (True or False for each) start elsewhere: turned by r, then moved by t, in all copies."""
        for k in range(self.e.batch):
            s = self.get(k)
            g = s[:GRAIN.itemsize*len(self.start)].view(GRAIN)
            g['x'][which] = g['x'][which] @ r.T+t
            g['q'][which] = [mat_quat(r @ quat_mat(q.astype(float))) for q in g['q'][which]] or 0
            self.set(k, s)

    def nodes(self, env=0):
        x = self.grains(env)
        return np.concatenate([x['x'], x['v']], 1).astype(np.float32)

    def grains(self, env=0, name=None):
        """Every grain (x, q, v, w) of one line of the scene, or of all."""
        x = self.get(env)[:GRAIN.itemsize*len(self.start)].view(GRAIN)
        return x[self.parts[self.names.index(name)]] if name else x

    def settled(self, env=0, name=None):
        """Where they are now, as `start` takes it."""
        x = self.grains(env, name)
        return np.concatenate([x['x'], x['q']], 1)
