"""Measure how far a hand or arm enters a moving object during a replay.

The engine pushes hand and arm back from 20 mm deep.
What still gets in, by force or at speed, does not count: `tools.run.judge` asks here before it calls a try good.
"""
from functools import lru_cache
import json
from os import stat

import numpy as np

from engine.compile import quat_mat

DEEP, LONG = .006, .15                                   # m, s. 261 good demonstrations: 1.7 mm at most
EVERY = 5                                                # ticks between two looks
ARM = 'link3', 'link4', 'link5', 'link6', 'link7'        # as REACHING in engine: the others touch nothing


class Solid:
    """Points on the surface of a body, and the depth below that surface; in its own frame."""

    def __init__(self, tri, n=700):
        from scipy.ndimage import distance_transform_edt         # only here: Blender's Python, which builds the models and scenes, has no scipy
        import tools.retarget as grids
        lo, hi = tri.min((0, 1)), tri.max((0, 1))
        self.cell = max(.003, (np.prod(hi-lo+.02)/6e6)**(1/3))
        usual, grids.CELL = grids.CELL, self.cell
        try:
            f = grids.Furniture(tri, (lo+hi)/2, (hi-lo)/2+2*self.cell)
        finally:
            grids.CELL = usual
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
        want += [i for i, b in enumerate(bodies) if b['kind'] == 'gripper' or b['name'] in ARM]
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
