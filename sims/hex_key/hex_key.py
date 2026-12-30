"""Source: https://huggingface.co/datasets/neocambrian-ai/Neocambrian-UMI-1000 (dataset) | 24–79 s | Licence: CC BY-NC 4.0

Pack the hex key set away: the 5, 4, 3 and 2.5 mm keys into their slots of the green case, then the lid over and shut. Two held grippers did it.

a CHAIN of five steps. Recording: Neocambrian-UMI-1000 episode 23888, about 24 to 79 s of "Packing allen key set", CC BY-NC 4.0 (NON-COMMERCIAL). World: x to the right along the hinge's
short side, y towards the wall, z from the table; the origin below the hinge of the case.

At 24 s the case lies open with the keys 10, 8 and 6 in it. Then 5, 4, 3, 2.5 and 2 go in, one after the other, and at about 75 s the lid is folded over and pressed shut. Between two combs of upright ribs each key has
a slot of its own, beside the last one. A finger is thicker than the way to the next larger key, so a key has to be let go above the ribs and pressed home. A key that lies across the ribs or half in stays wrong under the lid.

Measured in the wrist film (the 10 mm key is the ruler, +-3 %): ribs 1.1 thick, the ten middles of the comb to .3 mm: they fit the sizes 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10 with .4 of play each (+-.2), which are those of the
Taparia KM-9V; tray 72 to 75 by 130; ribs about as tall as the keys (5 +-1 beside the 5). Keys: ISO 2936 (long arm 80, short arm 28 for the 5; the tips in the film agree to 3 mm). The key of 1.5 is not in the film; that
of 2 is, but left out here: with it more pairs could touch than the engine keeps.
Assumed: height of tray and lid 10 each, floor 1.6, friction, weights; the lid just stays where it is let go (.15 N at its edge) and its catch holds 3 N at the front edge. In the film the person takes each key with one
hand, turns it in the other and lays it in; here the keys lie on the table the right way up.
Stand-in: ribs, tray and lid do not give.
THE PATH IS OURS.
"""
import numpy as np

from engine.materials import MU, catch, hinge, loose

FLOOR, X = .0016, dict(k25=(-.05160, -.00575), k3=(-.04735, -.0100), k4=(-.04235, -.0150), k5=(-.03635, -.0210), k6=(-.02935, -.0280), k8=(-.02085, -.0365), k10=(-.01035, -.0470))    # floor of the tray; the keys' bends in it (key_places in models/number_puzzle_and_bottles.py)
SIZE, MASS = dict(k10=10, k8=8, k6=6, k5=5, k4=4, k3=3, k25=2.5), dict(k10=.0965, k8=.0557, k6=.0284, k5=.0175, k4=.0099, k3=.0049, k25=.0030)
LONG = dict(k10=112, k8=100, k6=90, k5=80, k4=70, k3=63, k25=56)
LOOSE = dict(k5=(.150, -.110, 18.), k4=(.205, -.060, -12.), k3=(.265, -.105, 8.), k25=(.160, .050, 25.))

scene = dict(
    title='The hex key set packed away: each of the four loose keys flat in the slot of its size in the green case, beside the three keys that are in it, and the lid folded over them and shut', task='hex_key', exposure=1.6, clearance=.2,
    objects=[dict(name=k, model=('case_hex_key', dict(size=SIZE[k])), at=[x, y, .0001], yaw=a, **loose('metal', MASS[k])) for k, (x, y, a) in LOOSE.items()] +
            [dict(name=k, model=('case_hex_key', dict(size=SIZE[k])), at=[*X[k], FLOOR+.0002], yaw=0., **loose('metal', MASS[k])) for k in ('k6', 'k8', 'k10')] + [
        dict(name='case', model='green_case', at=[0, 0, .0001], yaw=0., **loose('plastic', .046), joints=dict(lid={**hinge(.029, .075, mu=MU['plastic'], friction=.011), **catch(3., .075, float(np.pi))})),
        dict(name='table', model='dark_table', at=[0, 0, 0], **loose('wood', 24.)),           # loose, as in reality: the open lid can only touch what is not fixed
        dict(name='room', model='fridge_room', at=[-.4, -.27, -.7401]),
    ],
    views=[dict(eye=(.10, -.42, .40), target=(.06, -.02, 0), fov=45), dict(eye=(-.10, -.16, .16), target=(-.03, 0, 0), fov=40)],
)


def _seated(r, k):
    """How far the long arm lies beside the middle of its slot, how high its top is over where it belongs, how far it lies along the slot (m)."""
    p, (x, y), s = r.points(k, 'case'), X[k], SIZE[k]*1e-3
    q = p[p[:, 1] > y+LONG[k]*.6e-3]
    if len(q) < 3:
        return 1., 1., 1.
    return max(abs(q[:, 0].min()-x+s/2), abs(q[:, 0].max()-x-s/2)), p[:, 2].max()-FLOOR-max(s*1.1547, .0046), p[:, 1].max()-y-LONG[k]*1e-3+s/2


def success(r):
    out = {}
    for k in SIZE:
        side, up, along = (float(v) for v in _seated(r, k))
        out[k] = side < .0013 and abs(up) < .0012 and abs(along) < .004
    out.update(lid_shut=float(r.angle('case/lid')) > 178., case_flat=r.tilt('case') < 1., still=max(r.speed(k) for k in ('case', *LOOSE)) < .03,
               released=min(np.linalg.norm(r.points(b, 'hand'), axis=1).min() for b in ('case', 'case/lid', *LOOSE)) > .012, lid_deg=float(r.angle('case/lid')))
    return out
