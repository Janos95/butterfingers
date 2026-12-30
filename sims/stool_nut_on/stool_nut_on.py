"""Source: https://holoassist.github.io/ (dataset) | 18–34 s | Licence: CDLA-Permissive-2.0

The whole nut of an upside-down stool: on by hand, tight by spanner. HoloAssist z100-july-13-22-marius_assemble, 18 to 34 s and 131 to 145 s, CDLA-Permissive-2.0.

Measured in full pictures of 896 x 504 at .77 to .91 mm a pixel, by the 320 mm seat (IKEA MARIUS): ring 15 mm outside, nut and washer about 13 mm (so a 10 mm nut, M6), spanner 85 to 88 mm long with a handle of 7 to 8 mm,
tubes 18 to 19 mm, 25 mm wide where they are flattened and cross.
Different from the video: there the person puts the nut on while the crossed legs are still in the air, before the seat, and tightens it at the end; here the seat is on already. The stool stands turned by 35 degrees, so that the arm finds room between its legs.
Assumed (stand-ins): spanner 4.5 mm thick with .125 mm of play on each side of the nut; bolt end 2 mm over the tight nut (7 turns); weights, the seat's holes; bolt, washer and stool are one piece.
Thread: helical contact with true pitch, the bolt stretches as it is tightened. A chain: a nut that starts askew or slips out of the fingers, a ring that stands on top of the nut instead of round it, a stool that is turned or tipped: each spoils the end."""
import numpy as np

from engine.threads import STOOL, facing, load
from engine.materials import loose

PLATE, SHANK, PITCH = .042, .039, .001                    # as in models/coffee_grinder.py: washer, where the bolt's thread begins; pitch of M6
YAW = 35.                                                 # of the stool
BEARING = (PLATE-SHANK, *STOOL[1:])

scene = dict(
    title='Put the nut from the table on the bolt in the middle of the upside-down stool and tighten it down on its washer with the ring spanner, tighter than fingers can. At the end the stool still stands in its place and the hand is free.', task='stool_nut_on', exposure=.4,
    metric_contacts=True, clearance=.125, start_over='path first',
    objects=[
        dict(name='stool', model='upturned_stool', at=[0, 0, .0001], yaw=YAW, **loose('metal', 1.9), thread_mu=.15, bearing=BEARING),
        dict(name='nut', model=('metric_nut', dict(d=.006, pitch=.001, height=.005, flats=.010, play=.00015)), at=[.300, .020, .0001], yaw=20., **{**loose('metal', .0025), 'friction': .55, 'roll': 1e-9, 'thread_mu': .15}),
        dict(name='spanner', model=('flat_spanner', dict(thick=.0045)), at=[.235, .035, .0001], yaw=-70., **loose('metal', .016)),
        dict(name='desk', model='stool_desk', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.35, -.55, .55), target=(.06, 0, .05), fov=45), dict(eye=(.02, -.22, .30), target=(.02, 0, .03), fov=45)],
)


def success(r):
    A, a = r.frame('stool')
    N, n = facing(*r.frame('nut'), A[:, 2], .005)         # either face of it may lie on the washer
    p, M = A.T @ (n-a), A.T @ N
    turn, gap = np.arctan2(M[1, 0], M[0, 0]), p[2]-PLATE
    force = load(turn, p[2]-SHANK, BEARING)               # N, from how far the nut is turned beyond touching
    first = r.frame('stool', 0)
    return dict(nut_on_washer=abs(gap) < .0002 and np.hypot(*p[:2]) < .001 and M[2, 2] > .999, tight=force > 200, stool_stands=r.tilt('stool') < 2, stool_stays=np.linalg.norm(a-first[1]) < .03, still=r.speed('nut') < .02,
                released=min(np.linalg.norm(r.points(k, 'hand'), axis=1).min() for k in ('spanner', 'nut')) > .01, gap_mm=1e3*gap, force_n=force)
