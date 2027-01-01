"""Fill containers with liquid particles and read back their positions.

    scene['liquid'] = dict(name='water', liquid='water', ml=100, inside=(.1, 0, .03))

`inside`: any place inside the vessel that holds it at the start, in the scene; it is filled from below. Or start=(n x 3) says where every particle is; settled() below gives such a start.
What a liquid is, stands in LIQUIDS (engine/materials.py). d: how far its particles are apart, .003 m if not given; .002 for a test tube. Each stands for d^3.
"""
import ctypes as C

import numpy as np

from engine.compile import quat_mat
from engine.materials import LIQUIDS

MOST = 16384                                   # as in liquid.h
FULL = 1.0338                                            # the sum of the kernel over a regular grid of particles
REACH = 2.                                               # a particle feels others as far as 2 d


def filled(n, d, inside, tri):
    """n places in a vessel, on a grid of width d, from below. tri: every triangle around, in the scene."""
    from scipy.ndimage import label
    from scipy.spatial import cKDTree
    inside = np.asarray(inside, float)
    for wide in (.04, .08, .16, .32):
        k = 2*int(wide/d)                                # the grid on which a way is looked for is twice as fine: from one place to the next it must not lead through a wall
        lo, hi = inside-k*d/2-d, inside+k*d/2+d
        t = tri
        while True:                                      # the walls as points: large triangles are cut in halves, and what lies outside is dropped
            t = t[((t.max(1) > lo) & (t.min(1) < hi)).all(1)]
            side = np.linalg.norm(t-np.roll(t, -1, 1), axis=2)
            i, long = side.argmax(1), side.max(1) > 4*d
            if not long.any():
                break
            r = t[long][np.arange(long.sum())[:, None], (i[long, None]+np.arange(3)) % 3]
            m = (r[:, :1]+r[:, 1:2])/2
            t = np.concatenate([t[~long], np.concatenate([r[:, :1], m, r[:, 2:]], 1), np.concatenate([m, r[:, 1:]], 1)])
        u, v = np.meshgrid(np.arange(21)/20, np.arange(21)/20)
        u, v = u[u+v <= 1+1e-9], v[u+v <= 1+1e-9]
        dots = np.einsum('kc,ncx->nkx', np.stack([1-u-v, u, v], 1), t).reshape(-1, 3)
        g = np.arange(-k, k+1)*d/2
        at = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1)+inside
        far = cKDTree(dots).query(at.reshape(-1, 3), distance_upper_bound=.5*d, workers=8)[0].reshape(at.shape[:3])
        if far[k, k, k] < .47*d:
            raise ValueError(f'{inside} is in a wall, or closer to one than {.47*d}')
        for top in range(k+1, 2*k+2, 2):
            part, _ = label(far[:, :, :top] > .26*d)
            mine = part == part[k, k, k]
            if mine[[0, -1]].any() or mine[:, [0, -1]].any() or mine[:, :, 0].any():
                break                                    # it runs out, or the box is too small
            here = (mine & (far[:, :, :top] > .47*d))[::2, ::2, ::2]
            if here.sum() >= n:
                p = at[::2, ::2, ::2][:, :, :here.shape[2]][here]
                return p[np.argsort(p[:, 2], kind='stable')][:n]
    raise ValueError('the vessel is not closed, or too small for so much')


class Liquid:
    """The liquid of a scene. Its body is there for the picture alone: it carries the colour, and nothing touches it."""
    def __init__(self, x, a, bodies, mats):
        """Adds a body to the triangles `a` of the scene; `mats` with its material is then self.mats."""
        m = self.kind = {**LIQUIDS[x['liquid']], **{k: x[k] for k in ('colour', 'clear', 'tension', 'angle', 'viscosity', 'firm') if k in x}}
        d = self.d = x.get('d', .003)
        self.name, self.volume = x['name'], d**3
        if 'start' in x:
            self.start = np.asarray(x['start'], float)
        else:
            pos, of = a['pos'].reshape(-1, 3, 3).astype(float), a['body'].reshape(-1)
            tri = [pos[of == i] @ quat_mat(np.array(b['pose'][3:7], float)).T+np.array(b['pose'][:3], float) for i, b in enumerate(bodies) if b['kind'] not in ('gripper', 'link', 'cable')]
            self.start = filled(int(round(x['ml']*1e-6/d**3)), d, x['inside'], np.concatenate(tri))
        if len(self.start) > MOST:
            raise ValueError(f'{len(self.start)} particles: the engine takes {MOST}, so at most {MOST*d**3*1e6:.0f} ml with d = {d}')
        p = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])*1e-3
        t = p[[(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]]
        nrm = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
        new = dict(pos=t, nrm=np.repeat(nrm/np.linalg.norm(nrm, axis=1)[:, None], 3, 0), uv=np.zeros((4, 3, 2)), mat=np.full(4, len(mats)), body=np.full(4, len(bodies)), part=np.full(4, a['part'].max()+1))
        for k in a:
            a[k] = np.ascontiguousarray(np.concatenate([a[k], new[k].reshape(-1, *a[k].shape[1:]).astype(a[k].dtype)]))
        self.mats = np.concatenate([mats, np.array([[*m['colour'], .03, -1-m['clear'], 0, 0, 0, -1]], np.float32)])
        bodies.append(dict(name=self.name, kind='cable', pose=[0, 0, 0, 0, 0, 0, 1.]))

    def make(self, e):
        """After the engine knows its bodies."""
        self.e, lib, ptr, d, m = e, e.lib, lambda x: x.ctypes.data_as(C.c_void_p), self.d, self.kind
        mass, h = m['density']*d**3, e.params['dt']/e.params['substeps']
        # The surface: a particle of a flat one lacks bonds worth .29 d. To a wall: tension cos, over the depth in which one counts, .10417 * 2 d.
        pull = m['tension']*d/.29
        cling = m['tension']*np.cos(np.radians(m['angle']))*d**3/(.10417*REACH*d)
        thick = min(6*h*m['viscosity']/(.2*(REACH*d)**2), .5)
        what = np.array([d, REACH*d, mass, d**3, FULL, m['firm'], pull, cling, thick, 2*thick], np.float32)
        start = np.zeros((len(self.start), 4), np.float32)
        start[:, :3], start[:, 3] = self.start, np.arange(len(start), dtype=np.int32).view(np.float32)
        lib.mesh_liquid.argtypes, lib.mesh_liquid_state.argtypes = [C.c_void_p, C.c_int]+[C.c_void_p]*2, [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
        e.check(lib.mesh_liquid(e.h, len(start), ptr(what), ptr(start)))

    def reset(self, env=-1):
        self.e.check(self.e.lib.mesh_liquid_state(self.e.h, env, 2, None, None))

    def get(self, env=0):
        """Everything one copy has: put it back with `set`, into any copy."""
        n = C.c_longlong()
        self.e.check(self.e.lib.mesh_liquid_state(self.e.h, env, 0, None, C.byref(n)))
        x = np.empty(n.value, np.uint8)
        self.e.check(self.e.lib.mesh_liquid_state(self.e.h, env, 0, x.ctypes.data_as(C.c_void_p), C.byref(n)))
        return x

    def set(self, env, x):
        self.e.check(self.e.lib.mesh_liquid_state(self.e.h, env, 1, x.ctypes.data_as(C.c_void_p), C.byref(C.c_longlong())))

    def drops(self, env=0):
        """Place and speed of every particle, always in the same order."""
        n = len(self.start)
        x = self.get(env)[:32*n].view(np.float32).reshape(2, n, 4)
        i = np.argsort(x[0, :, 3].view(np.int32))
        return x[0, i, :3], x[1, i, :3]

    def carry(self, which, r, t):
        """These particles (True or False for each) start elsewhere: turned by r, then moved by t, in all copies."""
        n = len(self.start)
        for k in range(self.e.batch):
            s = self.get(k)
            x = s[:16*n].view(np.float32).reshape(n, 4)
            here = which[x[:, 3].view(np.int32)]
            x[here, :3] = x[here, :3] @ r.T+t
            self.set(k, s)

    def nodes(self, env=0):
        return np.concatenate(self.drops(env), 1)

    def dense(self, env=0):
        """How much the most squeezed particle is squeezed, and how many rounds the solver has made since the start."""
        x = self.get(env)[-8:]
        return float(x[:4].view(np.float32)[0]), int(x[4:].view(np.int32)[0])

    def settled(self, env=0):
        """Where it is now, as `start` takes it."""
        return self.drops(env)[0]


class Drops(list):
    """Where every particle was, tick by tick: what a try remembers of a liquid. 100 ml are 44 KB a tick, so of all but the last FULL_FOR ticks only every tenth is kept, and stands for the nine after it.
    For rules it is as an array (ticks, particles, 3) of which one asks for one tick or a few: x[i], x[i:j]."""
    FULL_FOR, EVERY = 300, 10
    size = 0                                             # nothing for engine.limits.broken to look at again: Group.run does at every tick

    def extend(self, rows):
        new = [a.copy() for a in rows]                   # not views: one of them would hold on to all of its block
        first = max(0, len(self)-self.FULL_FOR)
        super().extend(new)
        for i in range(first-first % self.EVERY, len(self)-self.FULL_FOR):
            self[i] = self[i-i % self.EVERY]
