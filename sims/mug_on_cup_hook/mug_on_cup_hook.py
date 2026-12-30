"""Source: https://hd-epic.github.io/ (dataset) | 1063.9–1066 s | Licence: CC BY-NC 4.0

Hang the cream mug on the free hook under the shelf, between the dotted mug and the orange one.

Recording: HD-EPIC P05-20240425-201444, 1063.9 to 1066 s (CC BY-NC 4.0, NON-COMMERCIAL); hands only, so the path is ours. The mug comes from the dishwasher and is in the hand from the start.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

UNDER, STEP, BAR, EAR = .46, .100, .008, .55              # as in models/mug_shelf.py
R, H, OUT = .038, .088, .027
BED = np.array([0, -.008, -.0245])                        # lowest place in the hook, on its wire, seen from where the hook leaves the shelf


def hung(x, r, h, out, swing=0., yaw=0., mouth=-1):
    """Place and turn of a mug that hangs by its handle: mouth to the left (-1), swung by `swing` degrees about the hook, turned by `yaw` about the vertical."""
    c, s = np.cos(np.radians(swing)), np.sin(np.radians(swing))
    a, b = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    up, axis = np.array([s, 0, c]), np.array([mouth*c, 0, -mouth*s])
    q = np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])@np.stack([up, np.cross(axis, up), axis], 1)
    p = np.array([x, 0, UNDER])+BED-q@np.array([r+out-BAR/2, 0, h*EAR])
    return dict(at=p.round(5).tolist(), quat=np.round(mat_quat(q), 5).tolist())


START = dict(at=[-0.045, -0.27, 0.2116], quat=[0, 0, 0, 1])

scene = dict(
    title='Hang the cream mug by its handle on the free hook under the shelf, between the dotted mug and the orange mug, and let go of it',
    task='mug_on_cup_hook', exposure=.4, holding=.0764, start_over='path first',
    objects=[
        dict(name='mug', model='mug_shelf', **START, **loose('glaze', .32)),
        dict(name='dotted_mug', model=('mug_shelf', dict(r=.037, h=.086, look='dotted')), **hung(-STEP, .037, .086, .027, swing=12), **loose('glaze', .30)),
        dict(name='orange_mug', model=('mug_shelf', dict(r=.034, h=.084, out=.025, look='orange')), **hung(STEP, .034, .084, .025, swing=13), **loose('glaze', .27)),
        *[dict(name=f'hook_{k}', model='steel_hook', at=[STEP*x, 0, UNDER]) for k, x in enumerate((-1, 0, 1, 2, 3))],
        dict(name='shelf', model='dark_shelf', at=[0, 0, UNDER]),
        *[dict(name=f'shelf_mug_{k}', model=('mug_shelf', dict(r=.039-.001*(k % 3), look=('blue', 'cream', 'blue', 'dotted')[k % 4])), at=[-.33+.112*k, .035, UNDER+.0221], yaw=(20, -35, 10, -80, -20, 0)[k % 6]) for k in range(6)],
        dict(name='kitchen', model='mug_wall', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.25, -.75, .75), target=(0, -.05, .40), fov=45), dict(eye=(-.30, -.32, .40), target=(0, 0, .42), fov=45)],
)


def success(r):
    hook = np.array([0, 0, UNDER])+BED-[0, 0, .0015]      # middle of the wire where the handle comes to lie, in the hole of the handle?
    p = r.local(hook, 'mug')-[R, 0, H*EAR]
    away = [np.linalg.norm(r.track(n)[-1][:3]-r.track(n)[0][:3]) for n in ('dotted_mug', 'orange_mug')]
    return dict(hook_in_handle=bool(0 < p[0] < OUT and abs(p[1]) < .012 and abs(p[2]) < .017), hangs=bool(r.points('mug')[:, 2].min() > .20), swings_gently=r.speed('mug') < .25,
                others_hang=max(away) < .05, released=bool(np.linalg.norm(r.points('mug', 'hand'), axis=1).min() > .01), above_wire_mm=1e3*p[0])
