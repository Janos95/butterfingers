"""Source: https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0284444.s003 | 5–75.8 s | Licence: CC BY 4.0

a chain. Put a flow chamber together: five discs and rings into the bore of a metal holder, a metal ring over them.

From PLOS ONE 10.1371/journal.pone.0284444, S2 Video, 5 to 75.8 s (CC BY 4.0), one uncut shot. Seen there: a gloved hand lays the wide rubber ring into the holder (22 s), the glass disc with the two orange grooves (32 s), with tweezers the
pink rubber disc with a small window, moved until the window reaches from groove to groove (44 to 52 s), the thin cover glass (58 s), the white ring (63 s) and at last the wide metal ring (72.5 s), which hides all edges.
Sizes: the discs of such chambers are 40 mm wide; from that, +-15 %: bore 41.4 mm, 5.8 mm deep to its ledge, metal ring 75 mm wide. Discs 40 mm, white ring 39 mm.
Guessed: thicknesses (rubber 1.0, glass 1.5, cover glass .8, white ring 2.5 mm), masses, friction, the fits (.7 mm all round), what the hand takes them from.
STAND-INS: the rubber ring and rubber disc are stiff, not soft: they cannot fold or wrinkle. The cover glass is .8 mm thick, a real one .17 to .5 mm, and does not break. The parts lie on low stands, narrower than they are, instead of on a
cloth. No tissue on the cover glass, no water. The metal ring is laid on; how it is locked is not seen in the film.
What is hard: (b) flat in the bore and turned right at the same time, (c) (d) a disc that stands on the rim or is left out carries all that come after it: only the end is 1 to 3 mm too high, and the lower ones cannot be reached then.
The path is ours, 30 s.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

RIM, DEEP = .0190, .0058                                 # as in models/pressure_cooker.py
ORDER = dict(ring=.0010, glass=.0015, rubber=.0010, cover=.0008, white=.0025)          # from below, with their thickness
LIES = dict(rubber=(-.16, 25.), cover=(-.08, 0.), white=(0., 0.), ring=(.08, 0.), glass=(.16, 70.))     # on the stands: x, turned by
MASS = dict(ring=.0012, glass=.0047, rubber=.0014, cover=.0025, white=.0032)
STAND, Y = .0072, -.180


def turned(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return mat_quat(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])).tolist()


scene = dict(
    title='Put the flow chamber together in the round metal holder. In its bore lie, from below, each flat: the orange rubber ring, the glass disc with the two grooves, the pink rubber disc with its window reaching from groove to groove, '
    'the clear glass disc and the white ring. The metal ring sits over them on the holder, level and all the way down',
    task='wc9_plos_0284444_s2', exposure=1.5,
    objects=[
        *[dict(name=n, model=('flow_part', dict(which=n)), at=[x, Y, STAND], quat=turned(a), **loose('rubber' if n in ('ring', 'rubber') else 'glass' if n in ('glass', 'cover') else 'plastic', MASS[n])) for n, (x, a) in LIES.items()],
        dict(name='collar', model=('flow_part', dict(which='collar')), at=[.135, -.050, .0071], **loose('metal', .085)),
        dict(name='table', model='flow_table', at=[0, 0, 0]),
        dict(name='room', model='printer_room', at=[0, .1, -.12]),
    ],
    views=[dict(eye=(.12, -.50, .36), target=(-.005, -.075, 0), fov=50), dict(eye=(.03, -.13, .11), target=(0, 0, .015), fov=40)],
)


def success(r):
    out, seen, z = {}, {}, RIM-DEEP
    for n, h in ORDER.items():
        R, t = r.frame(n)
        tilt = float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1))))
        low = t[2] if R[2, 2] > 0 else t[2]-h
        out[f'{n}_flat_in_its_place'] = bool(abs(low-z) < .0003 and tilt < .8 and np.hypot(t[0], t[1]) < .0012)
        seen[f'{n}_high_mm'], seen[f'{n}_tilt_deg'] = 1e3*(low-z), tilt
        z += h
    R, t = r.frame('collar')
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    out['collar_down'] = bool(abs(t[2]-z) < .0004 and tilt < .8)
    g, w = r.frame('glass')[0][:2, 0], r.frame('rubber')[0][:2, 0]
    turn = float(np.degrees(np.arccos(np.clip(abs(g @ w), 0, 1))))
    out['window_between_grooves'] = turn < 12
    names = [*ORDER, 'collar']
    hands = [r.frame(h)[1] for h in ('hand', 'hand2') if h in r.e.names]
    out.update(let_go=min(np.linalg.norm(r.points('collar')-y, axis=1).min() for y in hands) > .025, still=max(r.speed(n) for n in names) < .02)
    return dict(**out, window_turned_deg=turn, collar_high_mm=1e3*(t[2]-z), collar_tilt_deg=tilt, **seen)
