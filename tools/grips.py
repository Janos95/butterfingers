"""Does the Franka hold what it carries, as the recorded hand does? A thing may also ride on closed jaws, or hang on one finger: the rule passes, and every other check too.

    python -m tools.grips NAME ... [--out FILE.jsonl]           1.5 GB of the card, about a minute per sim

Both hands replay the sim. For every loose thing: how far it goes while the hand touches it, and which share of that way both jaws press on it from opposite sides (engine.success.gripped).
FAIL      the recorded hand grips the thing (for half of the way or more) and the Franka carries it most of the way without: it holds it by luck.
DOUBTFUL  the Franka grips it for a much smaller share than the recorded hand (under .7 of that), or moves it by hand less than half as far; or both grip it, but the Franka's jaws stand over 6 mm further apart or closer.
          Another width may be right: the Franka's pads are flat and 18 mm wide, the Robotiq's 22; look whether both hold it at the same place.
ok        both grip it, or neither does: pushing, hooking and scooping are no grip with the recorded hand either, and if its jaws never close, nothing is.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from engine.success import EVERY, gripped
from engine import patient
from tools.run import demo, play, arm_demo

WAY, UP = .03, .02                                       # m that a thing must be carried to count; m lifted
GRIPS, RIDES, LESS, LEAST, WIDE = .5, .5, .7, .5, .006


def ways(names, arm, paths=None):
    """For each of these, one sim, or for these paths (t, goals, arm) of it: {thing: way while touched, share of it gripped, way and share while lifted, median gap of the jaws in the grip}, and do the jaws close?"""
    paths = paths or [arm_demo(n) if arm else (*demo(n), None) for n in names]
    long = max(len(g) for _, g, _ in paths)
    goals = np.stack([np.concatenate([g, np.repeat(g[-1:], long-len(g), 0)]) for _, g, _ in paths], 1)
    e = patient(names[0], batch=len(names), bake=None, arm=paths[0][2])
    hand = {i for i, b in enumerate(e.bodies) if b['kind'] == 'gripper'}
    free = [i for i, b in enumerate(e.bodies) if b['kind'] == 'free']
    grips, touch = [[] for _ in names], [[] for _ in names]

    def each(tick):
        state = e.state()[0]
        for k, (_, g, _) in enumerate(paths):
            if tick >= len(g):
                continue
            rows = e.contacts(k)
            grips[k].append(gripped(e, rows, state[k]))
            pairs = {(int(a), int(b)) for a, b in rows[:, :2]}
            touch[k].append({b if a in hand else a for a, b in pairs if (a in hand) != (b in hand)})
    states, every = play(e, goals, each, every=EVERY)[0], []
    for k, (_, g, _) in enumerate(paths):
        q, out = states[::EVERY, k][:len(grips[k])], {}
        for i in free:
            on, held = np.array([i in x or i in y for x, y in zip(touch[k], grips[k])]), np.array([i in x for x in grips[k]])
            step = np.linalg.norm(np.diff(q[:, i, :3], axis=0, prepend=q[:1, i, :3]), axis=1)
            up = q[:, i, 2] > q[0, i, 2]+UP
            share = lambda m: (round(float(step[m].sum()), 3), round(float(step[m & held].sum()/max(step[m].sum(), 1e-9)), 2))
            far, part = share(on)
            if not far:
                continue
            high, part_up = share(on & up)
            gap = [q[t, e.hands[grips[k][t][i]], 13] for t in np.flatnonzero(held)]
            out[e.names[i]] = dict(way=far, gripped=part, lifted=high, lifted_gripped=part_up, gap=round(1e3*float(np.median(gap)), 1) if gap else None)
        w = np.asarray(g)[..., 7]
        every.append((out, bool((w.max(0)-w.min(0)).max() > .004)))
    e.close()
    return every


def compare(name, franka=None):
    """(0 ok, 1 DOUBTFUL, 2 FAIL), text, the numbers of both hands. franka: its part of `ways`, if known."""
    ours, _ = franka or ways([name], True)[0]
    theirs, close = ways([name], False)[0]
    if not close:                                    # jaws that never close only push, also when both tips lie against a round thing
        theirs = {}
    worst, said = 0, []
    for n, r in theirs.items():
        if r['way'] < WAY or r['gripped'] < GRIPS:
            continue
        a = ours.get(n) or dict(way=0., gripped=0., gap=None)
        if a['way'] < LEAST*r['way']:
            worst = max(worst, 1)
            said.append(f'the Franka moves {n} only {100*a["way"]:.0f} cm by hand, the demo hand {100*r["way"]:.0f}')
        elif a['gripped'] < RIDES and (a['gripped'] < LESS*r['gripped']):
            worst = 2
            said.append(f'the Franka carries {n} {100*a["way"]:.0f} cm but grips it for only {a["gripped"]:.0%} of the way, the demo hand for {r["gripped"]:.0%}')
        elif a['gripped'] < LESS*r['gripped']:
            worst = max(worst, 1)
            said.append(f'the Franka grips {n} for {a["gripped"]:.0%} of its way, the demo hand for {r["gripped"]:.0%}')
        elif r['gap'] is not None and a['gap'] is not None and abs(a['gap']-r['gap']) > 1e3*WIDE:
            worst = max(worst, 1)
            said.append(f'jaws {a["gap"]:.0f} mm apart around {n} with the Franka, {r["gap"]:.0f} with the demo hand')
    return worst, '; '.join(said) or 'the Franka grips what the demo hand grips', dict(franka=ours, recorded=theirs)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sims', nargs='+'); a.add_argument('--out', type=Path)
    a = a.parse_args()
    for n in a.sims:
        try:
            worst, text, numbers = compare(n)
            row = dict(sim=n, worst=worst, text=text, **numbers)
        except Exception as x:
            row = dict(sim=n, error=f'{type(x).__name__}: {x}'[:300])
        print(('ERROR' if 'error' in row else ['ok', 'DOUBTFUL', 'FAIL'][row['worst']]), json.dumps(row), flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            with open(a.out, 'a') as f:
                f.write(json.dumps(row)+'\n')
