"""Source: https://holoassist.github.io/ | R087-27July-Coffee, 92–98 s | Licence: CDLA-Permissive-2.0

Wang et al., HoloAssist. Begin with the folded sleeve standing on edge, after
it has come out of the dispenser. Squeeze the folds together to open the
sleeve and lower the cup into it. The left hand still holds it at the cut.

Estimates from the hands: a roughly 90 mm rim, sleeve half as high as the
cup. Use a small 83 mm tall cup with a 62 mm rim and matching sleeve so a
parallel jaw can span the folds.
Coffee is part of the upright cup, with no slosh. Mass, friction, stiffness
and the springback of the folds are estimates.
"""
import numpy as np
from tools.run import path

N = 16
S = np.array([-.045, 0., 0.])
C = np.array([.085, .052, 0.])


def sleeve():
    # Two slightly bowed card faces. The scored edges are thin like paper.
    a = np.arange(N)*2/N
    u = 1-2*np.abs(1-a)
    ring = np.c_[.0055*np.sin(a*np.pi), .0375*u]
    p = np.array([(x, y, z) for z in (0, .019, .038) for x, y in ring])
    tri, folds = [], []
    for row in range(2):
        for i in range(N):
            j, k = row*N+i, row*N+(i+1)%N
            if i % (N//2) in (0, N//2-1):
                folds.extend([len(tri), len(tri)+1])
            tri.extend([(j, k, k+N), (k+N, j+N, j)])
    return dict(name='sleeve', stuff='card', patches={'paper': folds}, net=(p, np.array(tri)),
                at=S+[0, 0, .0002], colour=(.50, .245, .098))


scene = dict(
    title='Squeeze the folded brown sleeve open and lower the mint coffee cup into it. Keep the cup upright and fit it all the way down so the sleeve wraps around the lower half. You may keep holding them.',
    task='cup_sleeve', hands=2, head=[0, -.45, .5], exposure=.85,
    objects=[dict(name='cup', model='mint_coffee', at=C+[0, 0, .0001], mass=.120, friction=.5),
             dict(name='table', model=('table', dict(white=True)), at=[0, 0, 0]),
             dict(name='room', model='room', at=[0, 0, 0])],
    sheets=[sleeve()],
    views=[dict(eye=(.12, -.36, .32), target=(.01, .02, .048), fov=39),
           dict(eye=(.015, -.24, .11), target=(-.045, 0, .042), fov=35)])


def demo():
    b = np.radians(23)
    hold = np.array([[0, -np.sin(b), -np.cos(b)], [1, 0, 0], [0, -np.cos(b), np.sin(b)]]) @ np.diag([-1, -1, 1])
    down = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    grip = S+[-.002, 0, .019]
    left = [(0, grip+.09*hold[:, 2], hold, .080), (.65, grip, hold, .080),
            (.92, grip, hold, .080), (1.55, grip, hold, .050), (5.0, grip, hold, .050)]
    right = [(0, C+[0, 0, .16], down, .078), (1, C+[0, 0, .071], down, .078),
             (1.3, C+[0, 0, .071], down, .054), (1.6, C+[0, 0, .071], down, .054),
             (2.2, C+[0, 0, .14], down, .054), (3, S+[0, 0, .14], down, .054),
             (3.3, S+[0, 0, .118], down, .054), (4.2, S+[0, 0, .072], down, .054),
             (5.0, S+[0, 0, .072], down, .054)]
    # Both hands approach from outside the work, before lining up with the folds and cup.
    def approach(start, keys):
        return path([(0., start, keys[0][2], keys[0][3]),
                     *[(t+.85, p, r, w) for t, p, r, w in keys]])
    return np.concatenate([approach([.20, -.035, .17], right),
                           approach([-.21, -.085, .13], left)], axis=1)


def success(r):
    # Both faces must wrap around the cup, including near the lower edge.
    p = r.local(r.sheet('sleeve').p, 'cup').reshape(3, N, 3)
    x, y, z = p.transpose(2, 0, 1)
    theta = np.arctan2(y, x)
    turns = np.angle(np.exp(1j*(np.roll(theta, -1, axis=1)-theta))).sum(axis=1)
    return dict(wrapped=np.all(turns > np.pi), seated=z[0].min() > -.006 and z[2].min() > .031 and z[2].max() < .070,
                upright=r.tilt('cup') < 10, steady=r.speed('cup') < .035, lower_mm=z[0].min()*1000, upper_mm=z[2].min()*1000)
