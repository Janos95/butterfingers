"""Turn a fitted Franka path into relative MCP calls."""
import argparse
import json

import numpy as np

from engine import patient
from engine.batch import SIDES
from engine.motion import POINTS, curve
from engine.pose import quat_to_rot, rel_delta_tcp
from play.solution import Solution
from tools.run import SIMS, arm_demo, film


def fit(g, tol):
    """Use the coarsest even spacing that stays close at every tick, counting a radian as 10 cm."""
    strides = (50, 40, 30, 25, 20, 16, 12, 10, 8, 6, 5, 4, 3, 2, 1) if tol else (1,)
    for step in strides:
        t = np.arange(min(POINTS, (len(g)-2)//step+1)+1)*step
        index = np.minimum(t, len(g)-1)
        d = curve(t, g[index])[:len(g)]-g[:t[-1]+1]
        d[..., 3:7] *= .2
        if np.linalg.norm(d, axis=2).max() <= tol:
            return step, index[1:]


def convert(sim, g, tol):
    """Fit from the measured wrist at the start of each call. Prefer breaks at rest."""
    g = g.astype(float)
    q = g[..., 3:7]
    q[1:] *= np.cumprod(np.where((q[1:]*q[:-1]).sum(2) < 0, -1, 1), axis=0)[..., None]
    names = SIDES if sim.arms == 2 else ('waypoints',)
    while len(g) > 1:
        here = sim.states[0][-1][sim.e.hands]
        end = len(g)-1
        for h, p in enumerate(here):
            off = (g[:end+1, h, :3]-p[:3]) @ quat_to_rot(p[3:7])
            far = np.flatnonzero(abs(off).max(1) > .4)
            if len(far):
                end = int(far[0])-1
        if end < 1:
            raise ValueError('waypoint out of reach')
        step, t = fit(g[:end+1], tol)
        if t[-1] < len(g)-1:
            k = t[len(t)*2//3:]
            d = g[k+1]-g[k-1]
            d[..., 3:7] *= .2
            t = t[:len(t)*2//3+1+np.linalg.norm(d.reshape(len(k), -1), axis=1).argmin()]
        ways = dict(hz=100/step)
        for h, key in enumerate(names):
            ways[key] = [rel_delta_tcp(here[h], p, 5)+[round(float(np.clip(p[7]*1000, 0, 80)), 5)] for p in g[t, h]]
        yield dict(name='move', arguments=ways)
        g = g[t[-1]:]


def make(name, g, arm, tol=.001, movie=None):
    """Fit more closely only when replay misses."""
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tolerance must be positive")
    with Solution(patient(name, batch=4, arm=arm, bake=bool(movie)), g[0]) as sim:
        for scale in (1, .25, .0625, 0):
            if movie:
                sim.trace = []
            results = sim.play(convert(sim, g, tol*scale), ticks=len(g)-1)
            failed = [r for r in results if not r['success'] or r['lost']]
            if not failed:
                break
        if movie:
            path = np.concatenate([p for p, d in sim.trace])
            path = path[path[:, 0, 7] >= 0]
            film(sim.e, f'{name}-franka', path, np.arange(len(path))/100, movie, scripted=False)
        if failed:
            result = failed[0]
            missed = [k for k, v in result['checks'].items() if v is False]
            if result['lost']:
                missed.append(f"physics flags {result['lost']}")
            raise ValueError(f"{4-len(failed)}/4, missed " + ", ".join(missed))
        print(f"{name}: 4/4, moves {len(sim.calls)}, {results[0]['time']:.2f} s", flush=True)
        return json.dumps(sim.calls, separators=(',', ':'))


def save(file, calls):
    """Keep the fitted path, camera and any scene-specific data."""
    with np.load(file) as saved:
        data = dict(saved)
    data['calls'] = calls
    np.savez_compressed(file, **data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--mm', type=float, default=1., help='initial path tolerance in mm')
    a = parser.parse_args()
    _, g, arm = arm_demo(a.name)
    calls = make(a.name, g, arm, a.mm/1000)
    save(SIMS/a.name/f'{a.name}.npz', calls)
