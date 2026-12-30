"""Have the jaws sunk into something without the engine noticing? The true overlap along a replay, from the shapes alone. tools.run asks this after every replay.

    python -m tools.jaw_overlap NAME ... [--arm]                  1.5 GB of the card; also with every hand part and every 1 mm: --all
    python -m tools.jaw_overlap @all --arm

The engine finds a contact where a corner of one thing meets a face of the other, or a sharp edge a sharp edge. A flat pad across a long smooth face may give neither: the pad's
corners lie beside the thing, the corners of the thing's triangles beyond the pad. Then the jaws close too far, and the overlap tools.run prints knows nothing of it: 14 mm in a
bottle's neck (.24 printed), 7 mm in a round handle. Here every closed part of the jaws is compared with every part it may touch, every .3 s, as tools.initial_clearance does it at the
start. The depths of the left and the right jaw in the same thing are added: so much narrower than the thing are the jaws. Over MOST: FAIL. The remedy is in the model:
points about every 5 mm on the faces the jaws touch and only there (a ring every 5 mm on a turned handle), then the friction check again: more points, more contacts.
"""
import argparse
import json
import time

import numpy as np

from engine.compile import quat_mat
from tools.initial_clearance import deepest

MOST, EVERY = .004, .3                                   # m, both jaws together; s


def sunk(e, s, t, all_=False, points=None):
    """[(m, s, thing, part), ...], the worst moment for every body, deepest first. s: states of one copy (ticks, bodies, 14).
    points: a dict to be filled with {thing: how many corners of its triangles lie at the left and at the right jaw}, for every moment at which both touch it."""
    z = np.load(e.path)
    parts = [(p['body'], p['name'], z['pos'][z['part'] == i].astype(float)) for i, p in enumerate(json.loads(str(z['meta']))['parts'])]
    kind, name = ([b[k] for b in e.bodies] for k in ('kind', 'name'))
    own = [p for p in parts if kind[p[0]] == 'gripper' and (all_ or name[p[0]].startswith('jaw'))]
    other = [p for p in parts if kind[p[0]] not in ('gripper', 'link', 'cable')]
    worst, deep = {}, .0005
    near = -deep if points is None else deep
    for k in range(0, len(s), max(1, round(100*EVERY))):
        put = lambda tri, b: tri @ quat_mat(s[k, b, 3:7]).T+s[k, b, :3]
        theirs, found, at = {}, {}, {}
        box = lambda x: (x.min((0, 1)), x.max((0, 1)))
        for a, _, tri in own:
            mine = put(tri, a)
            lo, hi = box(mine)
            for j, (b, bn, bt) in enumerate(other):
                if j not in theirs:
                    x = put(bt, b)
                    theirs[j] = (x, *box(x))
                x, l, h = theirs[j]
                if np.any(lo > h+near) or np.any(hi < l-near):
                    continue
                got = [deepest(u, v, near, .0005, 60) for u, v in ((mine, x), (x, mine))]
                d = max(-g[0] for g in got)
                side = name[a].split('_')[1] if name[a].startswith('jaw') else ''
                if points is not None and any(g[1] is not None for g in got):
                    c = (np.unique(x.reshape(-1, 3).round(5), axis=0)-s[k, a, :3]) @ quat_mat(s[k, a, 3:7])
                    c = np.all((c > tri.min((0, 1))-.0015) & (c < tri.max((0, 1))+.0015), 1).sum()
                    at.setdefault(b, {}).setdefault(side, []).append(int(c))
                if d > deep and d > found.get(b, {}).get(side, (0,))[0]:
                    found.setdefault(b, {})[side] = d, bn
        for b, sides in at.items():
            if len(sides) > 1:
                points.setdefault(name[b], []).append(tuple(sum(v) for _, v in sorted(sides.items())))
        for b, sides in found.items():
            d = sum(v[0] for v in sides.values())
            if d > worst.get(b, (0,))[0]:
                worst[b] = d, float(t[min(k, len(t)-1)]), name[b], max(sides.values())[1]
    return sorted(worst.values(), reverse=True)


def main():
    from engine import patient
    from tools.run import arm_demo, demo, play
    from tools.tasks import named
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('--arm', action='store_true'); a.add_argument('--all', action='store_true')
    a = a.parse_args()
    for n in named(a.sims):
        try:
            t, goals, arm = arm_demo(n) if a.arm else (*demo(n), None)
            e = patient(n, bake=None, arm=arm)
            s, _, d = play(e, goals)
            clock = time.time()
            held = {}
            got = sunk(e, s[:, 0], t, a.all, held)
            e.close()
        except Exception as x:
            print(f'{n}: ERROR {type(x).__name__}: {x}', flush=True)
            continue
        bad = [g for g in got if g[0] > MOST]
        print(f'{"SUNK" if bad else "fine"} {n}: '+(', '.join(f'{1e3*d:.1f} mm in {part} at {when:.1f} s' for d, when, _, part in got[:3]) or 'nothing')
              + f'; the engine says {-1e3*d.min(0)[0, 0]:.2f} mm; held, corners at the jaws: '
              + (', '.join(f'{n_} {min(v, key=sum)} to {max(v, key=sum)}' for n_, v in held.items()) or 'none')+f'; {time.time()-clock:.0f} s', flush=True)


if __name__ == '__main__':
    main()
