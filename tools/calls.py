"""Turn a fitted Franka path into relative MCP calls."""
import argparse
import json

import numpy as np

from engine import patient
from engine.batch import DONE, SETTLE, SHORT, SIDES
from engine.pose import rel_delta_tcp
from play.solution import Solution
from tools.run import SIMS, arm_demo, film


def corners(g, tol, slow=False):
    """Keep bends farther than tol metres from the chord. Count rotation at a 10 cm radius."""
    if tol <= 0:
        raise ValueError('bend tolerance must be positive')
    x = g[:, :, :7].astype(float)
    x[:, :, 3:] *= .2
    x[1:, :, 3:] *= np.cumprod(np.where((x[1:, :, 3:]*x[:-1, :, 3:]).sum(2) < 0, -1, 1), axis=0)[:, :, None]
    x = x.reshape(len(x), -1)

    def split(a, b):
        d = x[b]-x[a]
        p = x[a:b+1]-x[a]
        u = np.clip(p @ d/max(d @ d, 1e-20), 0, 1)
        err = np.linalg.norm(p-u[:, None]*d, axis=1)
        j = a+err.argmax()
        if err.max() > tol:
            return split(a, j)+split(j, b)
        if b-a > 1 and np.linalg.norm(d) > .35:
            j = a+1+abs(u[1:-1]-.5).argmin()
            return split(a, j)+split(j, b)
        # A straight press can take seconds. Below 20 mm/s, sample it at the tool's waypoint interval.
        if slow and b-a > 2*SHORT and .00001 < np.linalg.norm(d) < .0002*(b-a):
            return [*range(a+SHORT, b-SHORT//2, SHORT), b]
        return [b] if np.linalg.norm(d) > .00001 else []

    return split(0, len(x)-1)


def grips(g, slow=False):
    """On retry, grip when the hand has slowed down at the bottom of its stroke."""
    for h, w in enumerate(g[:, :, 7].T):
        d = np.diff(w)
        moving = np.flatnonzero(abs(d) > 1e-7)
        breaks = (np.diff(moving) > 1) | (np.diff(np.sign(d[moving])) != 0)
        for group in np.split(moving, np.flatnonzero(breaks)+1):
            if len(group):
                a, b = group[0], group[-1]+1
                xyz = g[a:b+1, h, :3]
                z = xyz[:, 2]
                i = z.argmin()
                if slow:
                    speed = np.linalg.norm(np.gradient(xyz, axis=0), axis=1)
                    speed[z > z.min()+.00001] = np.inf  # within .01 mm of the bottom
                    j = len(z)-1-speed[::-1].argmin()
                    if not np.array_equal(g[a+i, :, :7], g[a+j, :, :7]):
                        i = j
                yield a+i, h, round(float(w[b])*1000, 3)


def strokes(g, tol, slow=False):
    start = 0
    for end, h, width in sorted(grips(g, slow))+[(len(g)-1, None, None)]:
        yield [start+i for i in corners(g[start:end+1], tol, slow)], h, width
        start = end


def convert(sim, g, tol=.001, *, plan=None):
    if plan is None:
        plan = strokes(g, tol)
    for indices, h, width in plan:
        points = g[indices]
        while len(points):
            here = sim.states[0][-1][sim.e.hands]
            ways = {}
            for i in range(sim.arms):
                key = SIDES[i] if sim.arms == 2 else 'waypoints'
                if np.abs(points[:6, i, :7]-sim.goal[0, i, :7]).max() > .00001:
                    ways[key] = [rel_delta_tcp(here[i], p[i]) for p in points[:6]]
            n = next((j for j in range(min(len(points), 6)) if any(max(map(abs, w[j][:3])) > 400 for w in ways.values())), 6)
            if not n:
                raise ValueError('waypoint out of reach')
            points = points[n:]
            ways = {key: w[:n] for key, w in ways.items()}
            if not ways:
                continue
            yield dict(name='move', arguments=ways)
        if h is not None:
            yield dict(name='grip', arguments={SIDES[h] if sim.arms == 2 else 'width_mm': width})
    # A premature done holds pose and grip, then play continues until success.
    moving = np.flatnonzero((np.abs(g-g[-1]) > 1e-6).any(axis=(1, 2)))
    hold = len(g)-1-(moving[-1]+1 if len(moving) else 0)
    for _ in range(0, max(1, hold), DONE+SETTLE):
        yield dict(name='done', arguments={})


def make(name, g, arm, tol=.001, movie=None):
    """Write only calls that solve from reset. tools.check also checks the three shifts."""
    with Solution(patient(name, arm=arm, bake=bool(movie)), g[0]) as sim:
        previous = None
        for slow in (False, True):
            plan = list(strokes(g, tol, slow))
            if plan == previous:
                break
            if movie:
                sim.trace = []
            result, = sim.play(convert(sim, g, plan=plan))
            if result['success'] and not result['lost']:
                break
            previous = plan
        if movie:
            path = np.concatenate([p for p, d in sim.trace])
            film(sim.e, f'{name}-franka', path, np.arange(len(path))/100, movie, scripted=False)
        if not result['success'] or result['lost']:
            missed = [k for k, v in result['checks'].items() if v is False]
            if result['lost']:
                missed.append(f"physics flags {result['lost']}")
            raise ValueError("missed " + ", ".join(missed))
        print(f"{name}: {len(sim.calls)} tool calls, {result['time']:.2f} s", flush=True)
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
    parser.add_argument('--mm', type=float, default=1., help='bend tolerance in mm')
    a = parser.parse_args()
    _, g, arm = arm_demo(a.name)
    calls = make(a.name, g, arm, a.mm/1000)
    save(SIMS/a.name/f'{a.name}.npz', calls)
