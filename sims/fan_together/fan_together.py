"""Source: https://huggingface.co/datasets/toloka/homer-v2 (dataset) | 685–900 s | Licence: CC BY 4.0

Put a table fan together: rear grille, its ring nut, the blade, the cap. HomER v2, video 724, 685 to 900 s (CC BY 4.0). a chain of four steps.

Grille over the shaft and the collar, its three holes on the motor's pins (it can lie on top of them and look right); ring nut on the collar's thread (390 degrees, pitch 4 mm), which holds the
grille; blade over the loose shaft, the slot in its hub on the cross pin (turned wrong it stands 4.5 mm too far out, behind the hub where nobody sees it, and the cap still goes on by a
turn); cap on the thread at the end of the shaft (pitch 2 mm), while blade and shaft turn along.
In the film: nut at 690 to 695 s, blade put on several times (732 to 740, 806 to 832), cap turned on at 836 to 847 s and taken off once more. The front grille is not part of it.

Guessed or changed: sizes from the pictures; both threads are right-handed (the film does not tell; many fans have left-hand ones) and have play like printed ones; pins, slot and weights; the shaft is
55 mm long, so that the hand gets round the nut without touching its end with the palm; the grille is that of fan_grille with fewer faces, and this task takes its place.
"""
import numpy as np

from engine import threads
from engine.materials import loose

SEAT, A = np.array([0, 0, .235]), np.radians(60)          # middle of the motor's face; lean of the shaft from upright
TURN = [0, float(np.sin(A/2)), 0, float(np.cos(A/2))]
TOP, FOOT = .003, .026                                     # along the shaft from that face: the grille's plate, the back end of the hub

scene = dict(
    title='Put the table fan together: round wire grille flat on the motor with the three small pins in its holes, white ring nut screwed down tight on it, blade all the way on the shaft, and the small white cap screwed onto the end of the shaft down to the blade',
    task='fan_together', exposure=.8, physics=dict(substeps=5, searches=5), metric_contacts=True,
    objects=[
        dict(name='grille', model='desk_fan_grille', at=[.02, -.40, .0002], yaw=20, **loose('plastic', .28)),
        dict(name='nut', model='fan_nut', at=[.33, -.16, .0002], yaw=132, thread_mu=.18, **loose('plastic', .022)),
        dict(name='blade', model='fan_blade', at=[.33, .17, .0095], yaw=40, **loose('plastic', .12)),
        dict(name='cap', model='fan_cap', at=[.41, -.09, .0002], yaw=5, thread_mu=.18, **loose('plastic', .010)),
        dict(name='shaft', model='fan_shaft', at=SEAT.tolist(), quat=TURN, **loose('metal', .045, glide=.06)),
        dict(name='collar', model='fan_collar', at=SEAT.tolist(), quat=TURN, thread_fixed=True, friction=.35),
        dict(name='fan', model='fan_stand', at=[0, 0, 0]),
        dict(name='table', model='fan_bench', at=[0, 0, 0]),
        dict(name='room', model='fan_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.50, -.72, .62), target=(.10, -.10, .12), fov=52), dict(eye=(.52, .52, .55), target=(.08, -.02, .17), fov=48)],
)


def success(r):
    S, s = r.frame('shaft')
    T, t = r.frame('collar')
    see = lambda n, F, f: (F.T@r.frame(n)[0], F.T@(r.frame(n)[1]-f))
    (G, g), (N, n), (B, b), (C, c) = see('grille', T, t), see('nut', T, t), see('blade', S, s), see('cap', *r.frame('blade'))
    lean = lambda R: np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    return dict(grille_flat=-.0005 < g[2] < .0008 and lean(G) < .4, nut_tight=-.0004 < n[2]-TOP < .0006 and lean(N) < .8, blade_on=-.0006 < b[2]-FOOT < .0007 and lean(B) < 2.5, cap_on=-.0004 < c[2]-.020 < .0007 and np.hypot(*c[:2]) < .0015 and lean(C) < 2.5,
                still=max(r.speed(q) for q in ('grille', 'nut', 'cap')) < .03, let_go=min(np.linalg.norm(r.points(q, 'hand'), axis=1).min() for q in ('grille', 'nut', 'blade', 'cap')) > .01,
                grille_mm=1e3*g[2], nut_mm=1e3*(n[2]-TOP), blade_mm=1e3*(b[2]-FOOT), cap_mm=1e3*(c[2]-.020), pin_deg=(np.degrees(np.arctan2(B[1, 0], B[0, 0]))+90) % 180-90)
