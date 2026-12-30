"""Source: https://archive.org/details/ReassemblingTheEngine | 358–404 s | Licence: PUBLIC DOMAIN

Chain in four steps: steel cup into the bore, washer on the boss, long spring into the cup, cap over the spring and screwed on against its push.
From: "Reassembling the Engine" (US Office of Education, archive.org/details/ReassemblingTheEngine, Public Domain Mark), 358-404 s.
No length is given in the film. Scale from the hand (finger 17 mm wide), about .55 mm a pixel of 480: boss 30 mm wide, spring 9 mm thick, it stands about 55 mm out of the boss, cap 25 to 28 mm wide with a hollow neck.
STAND-IN: the thread is coarser than in the film (3 mm a turn; the cap holds against the spring after about one turn, let go earlier it jumps off), so that the path stays short; the other hand and the spanner are left out, the cover is fixed; the spring (95 mm, .3 N/mm, 15 N when
closed) slides together in five pieces, cannot bow and weighs 25 g instead of about 5 (lighter, it broke through the cover when pressed on it); play of cup in bore 1.2 mm in all, of spring in cup 1.7; in the film the washer is put on the cap's neck, here it may lie on the boss before the cap comes.
"""
import numpy as np

from engine.materials import loose

TOP, FLOOR = .080, .035
UP, TURNED, LIES = [1, 0, 0, 0], [.7660444, .6427876, 0, 0], [0, 2**-.5, 0, 2**-.5]
CUP, SPRING, WASHER, CAP = (-.175, .085), (-.215, -.005), (-.115, -.105), (-.070, -.185)

scene = dict(
    title='Close the oil valve in the black engine cover: the steel cup lies at the bottom of the hole with its open end up, the spring stands in it, and the cap is screwed down over the spring until it clamps the copper washer against the rim of the hole.',
    task='oil_valve_closed', exposure=.7, metric_contacts=True,
    objects=[
        dict(name='cap', model='valve_cap', at=[*CAP, .0111], quat=TURNED, thread_mu=.12, **loose('metal', .060)),
        dict(name='cup', model='valve_plunger', at=[*CUP, .0081], quat=LIES, **loose('metal', .029)),
        dict(name='washer', model='valve_washer', at=[*WASHER, .0001], **loose('metal', .004)),
        dict(name='spring', model='valve_spring', at=[*SPRING, .00485], quat=LIES, **loose('metal', .005),
             joints={f'coil{k}': dict(mass=.005, friction=.01, damping=2.0, mu=.4, stiffness=1200., rest=0.) for k in (1, 2, 3, 4)}),
        dict(name='tap', model=('metric_nut', dict(d=.020, pitch=.003, height=.010, flats=.0235, play=.0002)), at=[0, 0, TOP-.0003], quat=UP, thread_fixed=True),
        dict(name='cover', model='valve_cover', at=[0, 0, 0]),
        dict(name='bench', model='valve_bench', at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.38, -.45, .42), target=(-.03, -.02, .06), fov=45), dict(eye=(-.25, .35, .30), target=(-.02, 0, .08), fov=45)],
)


def success(r):
    """Every part where it belongs, the cap down on the washer; the thing may be judged with the hand still near."""
    lean = lambda R, up=1.: float(np.degrees(np.arccos(np.clip(up*R[2, 2], -1, 1))))
    (A, a), (B, b), (C, c), (D, d) = (r.frame(n) for n in ('cup', 'spring', 'washer', 'cap'))
    off = lambda p: float(np.hypot(p[0], p[1])); x = r.states[-50:, r.index('cap'), :3]
    return dict(cup_open_end_up=lean(A) < 3 and abs(a[2]-FLOOR) < .001, spring_in_cup=lean(B) < 6 and abs(b[2]-FLOOR-.006) < .0012, washer_on_rim=abs(c[2]-TOP) < .0004 and off(c) < .0013,
                cap_down=abs(d[2]-TOP-.0015) < .0004 and lean(D, -1.) < 1. and off(d) < .0010, still=float(np.ptp(x, axis=0).max()) < .0002, cap_mm=1e3*float(d[2]-TOP-.0015), spring_mm=1e3*float(b[2]-FLOOR-.006))
