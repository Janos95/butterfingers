"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0036/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=18301.960,18354.120 | 18301.96–18354.12 s | Licence: CC BY 4.0

Simple World Lab, HiFi-UMI-2K 0036_1090, head camera. Two hands spread
one garment over the drying stand, return to the basket and hang another.
Estimated from the gripper span: small tops about 27 cm long, cotton,
with front and back moving together. Each is a two-ply sheet, with a
neckline and short sleeves. The basket is shallow and the garments have
separate folds rather than lying tangled. A tabletop stand with two rails
brings the work within reach of fixed arms. All dimensions are estimates.
"""
import numpy as np

from engine.materials import layers
from engine.soft import grid
from tools.run import path

RAILS = ((.50, .21), (.35, .16))
PICKS = (.210, -.006)


def top(name, y, patterned):
    flat, tri = grid((.24, .264), .024)
    x, u = flat.T
    j = np.rint((u+.132)/.024).astype(int)
    # Short sleeves and a scoop neck on the shoulder end.
    x *= np.interp(j, [0, 1, 3, 4, 11], [1.06, 1.35, 1.35, 1, 1])
    u += np.where(j == 0, .021*np.maximum(0, 1-abs(x)/.060), 0)
    # A fold near the hem. Each flank is two 24 mm edges long.
    k = np.clip(j-8, -2, 2)
    start = np.c_[x, y+u-.060-.016*k, .0071+(2-abs(k))*np.sqrt(.024**2-.008**2)]
    a, b = flat[tri].mean(1).T
    if patterned:
        colour = np.where(((np.floor(a/.024)+np.floor(b/.024)) % 2 == 0)[:, None],
                          [.63, .74, .85], [.43, .55, .70])
    else:
        colour = np.where((abs(a) < .060)[:, None], [.95, .93, .85], [.63, .58, .90])
        colour[(b < -.104) & (abs(a) < .072)] = [.84, .13, .09]
    return dict(name=name, net=(flat, tri), stuff=layers('tshirt', 2), colour=colour, start=start)


scene = dict(
    title='Take both shirts from the basket and hang one over each rail of the drying stand. Spread each shirt along the rail with cloth hanging down on both sides, then let go.',
    task='drying_rack', hands=2,
    objects=[dict(name='rack', model='drying_stand', at=[0, 0, 0]),
             dict(name='basket', model='slatted_hamper', at=[0, .052, 0]),
             dict(name='table', model='table', at=[0, 0, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[top('lilac', PICKS[0], False), top('check', PICKS[1], True)],
    views=[dict(eye=(.61, -.73, .82), target=(0, .19, .09), fov=49),
           dict(eye=(-.43, .89, .76), target=(0, .21, .09), fov=58)])


def demo():
    def hand(side):
        rot = np.array([[0, -side, 0], [side, 0, 0], [0, 0, 1]])
        keys = []
        for i, (pick, (y, z)) in enumerate(zip(PICKS, RAILS)):
            for t, x, v, h, gap in (
                    (0, .096, pick, .18, .060),
                    (.55, .096, pick, .017, .060),
                    (.73, .096, pick, .017, .060),
                    (1.04, .096, pick, .017, .001),
                    (1.22, .096, pick, .017, .001),
                    (2.12, .098, pick, z+.15, .001),
                    (2.96, .098, y-.065, z+.12, .001),
                    (3.46, .098, y+.036, z+.059, .001),
                    (3.80, .098, y+.036, z+.039, .001),
                    (4.06, .098, y+.036, z+.039, .060),
                    (4.55, .098, y+.036, z+.115, .060)):
                keys.append((i*6+t, (side*x, v, h), rot, gap))
        return path(keys+[(14.3, *keys[-1][1:])])
    return np.concatenate([hand(1), hand(-1)], axis=1)


def success(r):
    shirts = [r.sheet(name) for name in ('lilac', 'check')]

    def hangs(p, y, z):
        x, v, h = p.T
        over = (np.hypot(v-y, h-z) < .024) & (h >= z) & (abs(x) < .215)
        below = h < z-.035
        return (over.any() and np.ptp(x[over]) > .14 and
                min(np.mean(below & (s*(v-y) > .008)) for s in (-1, 1)) > .12 and h.min() > .005)

    return dict(both_hung=any(all(hangs(c.p, *rail) for c, rail in zip(shirts, order))
                              for order in (RAILS, RAILS[::-1])),
                released=all(c.let_go() for c in shirts), settled=max(c.still() for c in shirts) < .012)
