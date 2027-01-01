"""Measure how far a hand or arm enters a moving object during a replay.

The engine pushes hand and arm back from 20 mm deep.
What still gets in, by force or at speed, does not count: `tools.run.judge` asks here before it calls a try good.
"""
from functools import lru_cache
import json
from os import stat

import numpy as np

from engine.collision_pairs import REACHING
from engine.compile import quat_mat
from engine.mesh_geometry import subdivide

DEEP, LONG = .006, .15                                   # m, s. 261 good demonstrations: 1.7 mm at most
EVERY = 5                                                # ticks between two looks
CELL = .008


class Furniture:
    """Which cells of a grid lie inside the fixed scenery: signed crossings of the surfaces, summed upwards."""

    def __init__(self, tri, middle, half=(1.3, 1.3, 1.5), parts=None, cell=CELL):
        self.cell = cell
        self.lo = np.asarray(middle)-half
        self.n = np.ceil(2*np.asarray(half)/cell).astype(int)
        grid = np.zeros((self.n[0]*self.n[1], self.n[2]+1), np.int16)
        t = (tri-self.lo)/cell-.5+[1.7e-4, 2.9e-4, 0]     # cell units; columns never run exactly along an edge
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        first = np.clip(np.ceil(t[..., :2].min(1)), 0, self.n[:2]).astype(int)
        last = np.clip(np.floor(t[..., :2].max(1)), -1, self.n[:2]-1).astype(int)
        size = np.maximum(last-first+1, 0)
        count = size[:, 0]*size[:, 1]*(np.abs(area) > 1e-9)
        for part in np.array_split(np.flatnonzero(count), max(1, count.sum()//4000000)):
            k = np.repeat(part, count[part])
            i = np.arange(len(k))-np.repeat(np.cumsum(count[part])-count[part], count[part])
            x, y = first[k, 0]+i // size[k, 1], first[k, 1]+i % size[k, 1]
            u = ((x-a[k, 0])*(c[k, 1]-a[k, 1])-(y-a[k, 1])*(c[k, 0]-a[k, 0]))/area[k]
            v = ((b[k, 0]-a[k, 0])*(y-a[k, 1])-(b[k, 1]-a[k, 1])*(x-a[k, 0]))/area[k]
            hit = (u >= 0) & (v >= 0) & (u+v <= 1)
            z = a[k, 2]+u*(b[k, 2]-a[k, 2])+v*(c[k, 2]-a[k, 2])
            cell_z = np.clip(np.ceil(z), 0, self.n[2]).astype(int)
            np.add.at(grid, ((x*self.n[1]+y)[hit], cell_z[hit]), -np.sign(area[k]).astype(np.int16)[hit])      # entering from below: a face that looks down
        self.solid = (np.cumsum(grid, 1)[:, :-1] > 0).reshape(self.n)
        if parts is not None:
            self.wires(tri, parts)

    def wires(self, tri, part):
        """The cells miss what is thinner than they are, like the guard of a fan. So of every part under 4 mm all cells are filled that its surface runs through."""
        n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        k = part-part.min()
        volume, area = np.bincount(k, ((tri[:, 0]-self.lo)*n).sum(1)/6), np.bincount(k, np.linalg.norm(n, axis=1)/2)
        t = tri[2*np.abs(volume[k]) < .004*area[k]]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        long = np.max([np.linalg.norm(b-a, axis=1), np.linalg.norm(c-b, axis=1), np.linalg.norm(a-c, axis=1)], 0)
        t = t[(t.max(1) > self.lo).all(1) & (t.min(1) < self.lo+self.n*self.cell).all(1) & (long > 0)]
        if len(t):
            self.fill(subdivide(t, self.cell/2, rounds=30).mean(1))

    def fill(self, p):
        i = np.floor((p-self.lo)/self.cell).astype(int)
        i = i[((i >= 0) & (i < self.n)).all(1)]
        self.solid[i[:, 0], i[:, 1], i[:, 2]] = True

    def __call__(self, p):
        i = np.floor((p-self.lo)/self.cell).astype(int)
        ok = ((i >= 0) & (i < self.n)).all(-1)
        i = np.where(ok[..., None], i, 0)
        return self.solid[i[..., 0], i[..., 1], i[..., 2]] & ok


class Solid:
    """Points on the surface of a body, and the depth below that surface; in its own frame."""

    def __init__(self, tri, n=700):
        from scipy.ndimage import distance_transform_edt         # only here: Blender's Python, which builds the models and scenes, has no scipy
        lo, hi = tri.min((0, 1)), tri.max((0, 1))
        self.cell = max(.003, (np.prod(hi-lo+.02)/6e6)**(1/3))
        f = Furniture(tri, (lo+hi)/2, (hi-lo)/2+2*self.cell, cell=self.cell)
        self.lo, self.deep = f.lo, np.pad(np.maximum(distance_transform_edt(f.solid)-.5, 0).astype(np.float32)*self.cell, 1)
        r = np.random.default_rng(0)
        area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
        self.points = np.einsum('ij,ijk->ik', r.dirichlet((1, 1, 1), n), tri[r.choice(len(tri), n, p=area/area.sum())])
        self.middle = (lo+hi)/2
        self.radius = np.linalg.norm(hi-lo)/2

    def __call__(self, p):
        i = np.clip(np.floor((p-self.lo)/self.cell).astype(int)+1, 0, np.array(self.deep.shape)-1)
        return self.deep[i[..., 0], i[..., 1], i[..., 2]]


@lru_cache(8)
def solids(path, made):
    z = np.load(path)
    bodies, pos, of = json.loads(str(z['meta']))['bodies'], z['pos'].astype(float), z['body']
    want = [i for i, b in enumerate(bodies) if b['kind'] in ('hinge', 'slide')]
    if want:
        want += [i for i, b in enumerate(bodies) if b['kind'] == 'gripper' or b['name'] in REACHING]
    return {i: Solid(pos[of == i].reshape(-1, 3, 3), 2500 if bodies[i]['kind'] in ('hinge', 'slide') else 700) for i in want if (of == i).any()}, bodies


def depths(path, s, every=EVERY):
    """{(jointed thing, part of hand or arm): depth in m at every `every`th tick}, only what goes in at all. s: (ticks, bodies, 14)."""
    solid, bodies = solids(str(path), stat(path).st_mtime)
    s = s[::every].astype(float)
    turn = {i: np.stack([quat_mat(q/np.linalg.norm(q)) for q in s[:, i, 3:7]]) for i in solid}
    mid = {i: np.einsum('tij,j->ti', turn[i], solid[i].middle)+s[:, i, :3] for i in solid}
    out = {}
    for j in (i for i in solid if bodies[i]['kind'] in ('hinge', 'slide')):
        for k in (i for i in solid if bodies[i]['kind'] not in ('hinge', 'slide')):
            t = np.flatnonzero(np.linalg.norm(mid[j]-mid[k], axis=1) < solid[j].radius+solid[k].radius)
            if not len(t):
                continue
            d = np.zeros(len(s))
            for a, b in ((j, k), (k, j)):                # a thin panel is never deep in itself: ask both ways
                w = np.einsum('tij,nj->tni', turn[a][t], solid[a].points)+s[t, a, None, :3]-s[t, b, None, :3]
                d[t] = np.maximum(d[t], solid[b](np.einsum('tni,tij->tnj', w, turn[b][t])).max(1))
            if d.any():
                out[bodies[j]['name'], bodies[k]['name']] = d
    return out


def through(path, s, every=EVERY):
    """The worst of one try: dict(mm, seconds deeper than DEEP, thing, part, moved: what the joint did meanwhile), or None."""
    found = depths(path, s, every)
    if not found:
        return None
    names = [b['name'] for b in solids(str(path), stat(path).st_mtime)[1]]
    rows = []
    for thing in {a for a, _ in found}:
        d = np.max([v for (a, _), v in found.items() if a == thing], 0)
        part = max((v.max(), b) for (a, b), v in found.items() if a == thing)[1]
        q, deep = s[::every, names.index(thing), 13], d > DEEP
        rows.append(dict(mm=round(1e3*float(d.max()), 1), seconds=round(float(deep.sum())*every/100, 2), thing=thing, part=part,
                         moved=round(float(np.diff(q)[deep[1:] & deep[:-1]].sum()), 3)))
    return max(rows, key=lambda r: (r['seconds'], r['mm']))
