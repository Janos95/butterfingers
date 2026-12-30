"""Check pair limits and decide which objects can meet the base of an arm."""
import numpy as np

from .bindings import MAX_BODY, MAX_PAIR
from .mesh_geometry import quat_mat


REACHING = 'link3 link4 link5 link6 link7'.split()       # the links that come near things


def fits(bodies, corners, pinned=0):
    """Says so when a scene is too large for the engine; the same rule as in physics_create, which would only answer "invalid argument"."""
    n = sum(meet(a, b) for i, a in enumerate(bodies) for b in bodies[i+1:])-pinned
    if n > MAX_PAIR:
        loose = [b['name'] for b in bodies if b['kind'] == 'free']
        raise ValueError(f'Too many things that can touch each other: {n} pairs, the engine takes {MAX_PAIR} (MAX_PAIR). {len(loose)} loose things: {", ".join(loose)}. '
                         f'With one less it would be {n-sum(meet(a, b) for a in bodies for b in bodies if a["name"] == loose[-1] and a is not b) if loose else n}. Make things that never move part of the room.')
    if len(bodies) > MAX_BODY:
        raise ValueError(f'Too many bodies: {len(bodies)}, the engine takes {MAX_BODY} (MAX_BODY)')
    if corners >= 1 << 20:
        raise ValueError(f'Too many triangles: {corners//3}, the engine takes {(1 << 20)//3}')


def meet(a, b):
    x, y = a['kind'], b['kind']
    if 'cable' in (x, y):
        return False
    for p, q in ((a, b), (b, a)):
        if p['kind'] == 'link' and q['kind'] in ('link', 'gripper'):
            return p.get('side', 0) != q.get('side', q.get('hand', 0))
        if p['kind'] == 'link' and p['name'].removeprefix('left/') not in REACHING:
            return False
    jointed = [k in ('hinge', 'slide') for k in (x, y)]
    return not (x == y == 'gripper' and a['hand'] == b['hand'] or x == 'static' and jointed[1] or all(jointed) and a.get('group', '') == b.get('group', ''))


def near_base(e):
    """Which things the pedestal and the first links of the arm can meet, one number per link (a bit per body), and what is inside them at the start and so can not:
    such a sim needs another place for its arm. Last, what there is no pair left for, jointed things first served."""
    from engine.penetration import Solid
    z = np.load(e.path)
    pos, of = z['pos'].astype(float).reshape(-1, 3), z['body']
    of = np.repeat(of, len(pos)//len(of))
    if len(e.links) == 18:
        # Both robots feel every loose object, including at links 1 and 2.
        mask = sum(1 << i for i, b in enumerate(e.bodies) if b['kind'] in ('free', 'hinge', 'slide'))
        return [mask]*18, [], []
    q = e.arm.path[:1] if hasattr(e.arm, 'path') else e.arm.near[:1]
    e.arm.q = np.repeat(q, e.batch, 0)
    at = e.arm.place(np.zeros((e.batch, 1, 8)))[1][0]
    n = sum(meet(a, b) for i, a in enumerate(e.bodies) for b in e.bodies[i+1:])
    room = MAX_PAIR-n+e.pin_chain[1]
    out, inside, left = [0]*9, [], []
    things = sorted((b['kind'] == 'free', i) for i, b in enumerate(e.bodies) if b['kind'] in ('free', 'hinge', 'slide'))
    for _, i in things:
        turn, p = quat_mat(e.rest[i, 3:7].astype(float)), e.rest[i, :3].astype(float)
        for k, link in enumerate(e.links):
            if e.names[link] in REACHING or at[k, 2] < -5 or not (of == link).any():
                continue
            if room < 1:
                left.append((e.names[i], e.names[link]))
                continue
            r, c = quat_mat(at[k, 3:7].astype(float)), at[k, :3].astype(float)
            a, b = pos[of == i] @ turn.T+p, pos[of == link] @ r.T+c
            if (a.min(0) < b.max(0)).all() and (b.min(0) < a.max(0)).all():
                deep = 0
                for x, y in ((a, b), (b, a)):
                    s = Solid(y.reshape(-1, 3, 3))
                    deep = max(deep, s(Solid(x.reshape(-1, 3, 3), 2500).points).max())
                if deep > .002:
                    inside.append((e.names[i], e.names[link], round(1e3*float(deep), 1)))
                    continue
            out[k] |= 1 << i
            room -= 1
    return out, inside, left
