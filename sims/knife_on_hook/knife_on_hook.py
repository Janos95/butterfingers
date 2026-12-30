"""Source: https://hd-epic.github.io/ (dataset) | 1558.8–1561 s | Licence: CC BY-NC 4.0

Hang a butter knife by the slot in its handle on a hook of a small cutlery stand.

Recording: HD-EPIC P02-20240211-111822, 1558.8 to 1561 s (CC BY-NC 4.0, NON-COMMERCIAL). World: the worktop, z = 0; the stand's wooden front is y = 0 and faces the person at -y; x runs to the right.
Measured with the published camera poses in six pictures, a rigid stand fitted to them (+-3 mm): block 120 x 30 x 234, foot 30 to the front, hooks 32 apart, 40 long, their tips 26 below the block's top; knife 207 long, handle 113 x 20;
slot 4.6 x 20 (+-1), compared with the handle's width. What hangs on which hook is as in the film: one knife, two forks, two spoons, two tea spoons. Jar, paper roll, rack and microwave +-2 cm, and they do not move.
GUESSED: the wire's thickness (3.4) and that it rises 3.5 mm to its tip, the handles' thickness, weights, friction.
The knife is in the hand from the start (in the film the left hand gives it). THE PATH IS OURS (hands only in the film).
"""
import numpy as np

from engine.materials import loose

HOOK = (-.048, .2137)                                    # the left hook: its x, and the height of its upper side at the wood (ARM+WIRE in models/processor_blade.py); its tip is at y = -.040, 3.5 higher
START, GRIP = (-.030, -.230, .285), .031                 # the slot's upper end at the start; how far below it the jaws hold the handle: close under the slot, as near to its end as the fingers in the film


def hang(hook, k):
    """Where the k-th thing on a hook hangs."""
    y = -.0050-.0092*k
    a = np.radians(-3.7)/2                                # the handle leans against the rising wire
    return dict(at=[HOOK[0]+.032*hook, y, HOOK[1]-.0875*y+.0001], quat=[np.sin(a), 0, 0, np.cos(a)])


scene = dict(
    title='Hang the butter knife by the slot in its handle on the left hook of the small cutlery stand, in front of the knife that already hangs there, then let go of it',
    task='knife_on_hook', exposure=.6, holding=.0186, clearance=.4,
    objects=[
        dict(name='knife', model='table_knife', at=list(START), **loose('plastic', .050)),
        dict(name='stand', model='beech_stand', at=[0, 0, .0001], **loose('wood', .62)),
        dict(name='hanging_knife', model='table_knife', **hang(0, 0), **loose('plastic', .050)),
        dict(name='fork_1', model='hanging_fork', **hang(1, 0), **loose('plastic', .042)),
        dict(name='fork_2', model='hanging_fork', **hang(1, 1), **loose('plastic', .042)),
        dict(name='spoon_1', model='hanging_spoon', **hang(2, 0), **loose('plastic', .048)),
        dict(name='spoon_2', model='hanging_spoon', **hang(2, 1), **loose('plastic', .048)),
        dict(name='tea_spoon_1', model=('hanging_spoon', dict(k=.72)), **hang(3, 0), **loose('plastic', .028)),
        dict(name='tea_spoon_2', model=('hanging_spoon', dict(k=.72)), **hang(3, 1), **loose('plastic', .028)),
        dict(name='jar', model='glass_jar', at=[-.113, .088, .0001]),
        dict(name='paper_roll', model='wooden_paper_roll', at=[.175, .070, .0001]),
        dict(name='corner', model='grey_sink_corner', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.18, -.50, .55), target=(0, -.02, .15), fov=48), dict(eye=(-.42, -.24, .42), target=(-.02, -.02, .16), fov=45)],
)


def success(r):
    p, u = r.local(r.track('knife')[-1][:3], 'stand'), r.tilt('knife')
    return dict(on_the_left_hook=abs(p[0]-HOOK[0]) < .004 and -.040 < p[1] < -.003 and -.004 < p[2]-HOOK[1] < .008, hangs_down=u < 12, stand_stands=r.tilt('stand') < 3, still=r.speed('knife') < .03,
                others_hang=all(r.track(n)[-1][2] > .20 for n in ('hanging_knife', 'fork_1', 'fork_2', 'spoon_1', 'spoon_2', 'tea_spoon_1', 'tea_spoon_2')), released=np.linalg.norm(r.points('knife', 'hand'), axis=1).min() > .03)
