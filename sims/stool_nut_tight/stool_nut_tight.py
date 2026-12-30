"""Source: https://holoassist.github.io/ (dataset) | 131.5–140.5 s | Licence: CDLA-Permissive-2.0

Screw the last nut of an upside-down stool down with a ring spanner. HoloAssist z100-july-13-22-marius_assemble, 131.5 to 140.5 s, CDLA-Permissive-2.0.

Measured in full pictures of 896 x 504 at .77 to .91 mm a pixel, by the 320 mm seat (IKEA MARIUS): ring 15 mm outside, nut and washer about 13 mm (so a 10 mm nut, M6), spanner 85 to 88 mm long with a handle of 7 to 8 mm,
tubes 18 to 19 mm, 25 mm wide where they are flattened and cross.
Assumed (stand-ins): spanner 3 mm thick with .125 mm of play on each side of the nut, .4 mm left to go (144 degrees, one turn of the hand; the person regrips), weights, the seat's holes; the stool stands turned by 35 degrees, so that the arm finds room between its legs; bolt, washer and stool are one piece.
Thread: helical contact with true pitch, the bolt stretches as it is tightened. Hidden: the ring covers the nut, and the hand the ring; six angles fit, and two degrees or half a millimetre beside them the ring stays on top."""
import numpy as np

from engine.threads import STOOL
from engine.materials import loose

PLATE, SHANK, PITCH, GAP = .042, .039, .001, .0004        # as in models/coffee_grinder.py: washer, where the bolt's shank begins; pitch of M6; how far the nut stands over the washer at the start
YAW = 35.                                                 # of the stool
UP = PLATE+GAP-SHANK
NUT = YAW+360*((UP/PITCH) % 1)                            # a nut's height and turn on the thread belong together

scene = dict(
    title='Tighten the nut in the middle of the upside-down stool with the ring spanner until the nut sits firmly on its washer. At the end the stool stands and the hand has let go of the spanner.', task='stool_nut_tight', exposure=.4,
    metric_contacts=True, clearance=.125, start_over='path first',
    objects=[
        dict(name='stool', model='upturned_stool', at=[0, 0, .0001], yaw=YAW, **loose('metal', 1.9), thread_mu=.15, bearing=(PLATE-SHANK, *STOOL[1:])),
        dict(name='nut', model=('metric_nut', dict(d=.006, pitch=.001, height=.005, flats=.010, play=.00015)), at=[0, 0, .0001+PLATE+GAP], yaw=NUT, mass=.0025, friction=.15, roll=1e-9),
        dict(name='spanner', model='flat_spanner', at=[.235, .035, .0001], yaw=-70., **loose('metal', .016)),
        dict(name='desk', model='stool_desk', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.35, -.55, .55), target=(.06, 0, .05), fov=45), dict(eye=(.02, -.22, .30), target=(.02, 0, .03), fov=45)],
)


def success(r):
    n = len(r.states)
    k = np.unique(np.r_[np.arange(0, n, 5), n-1])
    F = [r.frame('stool', i) for i in k]
    nut = np.array([a[0].T @ r.frame('nut', i)[0] for a, i in zip(F, k)])
    turn = -np.diff(np.unwrap(np.arctan2(nut[:, 1, 0], nut[:, 0, 0])))
    # The middle of the flat spanner (3 mm, origin on one face), so that it may lie on the nut either way up.
    p = np.array([(r.track('spanner')[i]+.0015*r.frame('spanner', i)[0][:, 2]-a[1]) @ a[0] for a, i in zip(F, k)])
    q = np.array([(r.track('nut')[i]-a[1]) @ a[0] for a, i in zip(F, k)])
    around = (np.linalg.norm((p-q)[:, :2], axis=1) < .0012) & (np.abs((p-q)[:, 2]-.0025) < .0035)
    gap = q[-1, 2]-PLATE
    all_ = max(1e-6, turn.sum())
    # Still: measured over the last half second. The engine reports about 8 rad/s for a nut pressed on its thread that does not turn at all.
    return dict(nut_on_washer=-.0004 < gap < .00008, turned_down=all_ > np.radians(110), with_the_spanner=turn[around[1:]].sum() > .7*all_, stool_stands=r.tilt('stool') < 2, still=np.ptp(q[-11:], axis=0).max() < .0002 and np.abs(turn[-10:]).sum() < np.radians(2),
                released=np.linalg.norm(r.points('spanner', 'hand'), axis=1).min() > .02, gap_mm=1e3*gap, turned_deg=np.degrees(turn.sum()))
