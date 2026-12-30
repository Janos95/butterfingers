"""Source: https://www.youtube.com/watch?v=nTpZ0CgPCB0 | 94–126 s | Licence: CC BY

Lower the valve into the empty casing of a trumpet and turn it until its guide drops into the groove. Video: YouTube nTpZ0CgPCB0 (CC BY), 94 to 126 s.

The hand holds the valve by its finger button. The piston (17 mm) goes 87 mm deep; then the white guide lies on a ledge inside and the valve stands 3.5 mm too high. Turned by some 30 degrees (either way, one has to try) the guide drops into its groove.
Pressed down beside the groove the valve goes as deep as it should, but its spring lifts it again when it is let go. The second hand of the video only holds the trumpet: here it stands on a stand. The thread of the cap is left out, the video screws it on later.
Measured in full-size frames against the piston's 17.0 mm: all outer sizes, guide 3.9 x 3 mm, 28 mm from the rim to the ledge (from the barrel's length). Air around the piston .075 mm (really about .03); in the groove .15 mm a side.
STAND-IN: the cap sits fast on the valve (really it hangs loose on the stem); the ports inside the casing are not there. Guesses: depth of the groove 3.5 mm, its direction, spring 2.5 N at rest and .1 N/mm, weight 60 g.
Oil: a valve runs on valve oil, so its friction in the casing is .1 (oiled metal), not the dry .45; that of the guide the same. Let go beside the groove it stands 3.4 mm too high at every angle tried (six let-goes at 0, 60, 90 and -40 degrees).
Hidden: guide and groove are under the rim from the first third on, for both cameras. The height of the button beside its two neighbours is all that shows.
"""
import numpy as np

from engine.materials import loose

SEAT, GROOVE, TABLE = .098, 25., .74                      # as in library/trolley_and_umbrella.py; the table's top
START, YAW = np.array([-.045, -.060, TABLE+SEAT+.135]), -5.
scene = dict(
    title='Seat the valve fully in the empty trumpet casing so it stays level with the other two valves when released.', task='trumpet_valve', exposure=.6, holding=.0177, floor=0.,
    objects=[
        dict(name='valve', model='trumpet_valve', at=START.tolist(), yaw=YAW, **loose('metal', .058, glide=.1), joints={'guide': dict(mass=.002, friction=.05, damping=.5, stiffness=100., rest=-.025, mu=.03)}),
        dict(name='trumpet', model='trumpet', at=[0, 0, TABLE+.0002]),
        dict(name='desk', model=('white_leg_table', dict()), at=[0, .22, TABLE], yaw=180),
        dict(name='room', model=('loft', dict(x0=-2.6, x1=2.6, y0=-2.6, y1=1.4)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(-.05, -.45, 1.12), target=(0, 0, .88), fov=45), dict(eye=(-.35, -.30, 1.15), target=(0, 0, .88), fov=45)],
)


def success(r):
    R, o = r.frame('valve')
    turned = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    d = o-np.array([0, 0, TABLE+SEAT+.0002])
    return dict(in_the_casing=np.hypot(*d[:2]) < .001, as_deep_as_the_others=abs(d[2]) < .0012, guide_in_its_groove=abs((turned-GROOVE+180) % 360-180) < 5, upright=R[2, 2] > np.cos(np.radians(2)), still=r.speed('valve') < .05,
                let_go=np.linalg.norm(r.points('valve', 'hand'), axis=1).min() > .03 or r.released('valve', hands=('hand',), clearance=.002), height_mm=1e3*d[2], turned=turned)
