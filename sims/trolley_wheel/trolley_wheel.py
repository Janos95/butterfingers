"""Source: https://holoassist.github.io/ (dataset) | 42.2–45.6 s | Licence: CDLA-Permissive-2.0

Push the axle of the big wheel into the hole of the trolley's leg. HoloAssist (CDLA-Permissive-2.0), R098-1Aug-Navvis, 42.2 to 45.6 s: a scanner trolley is put together on a carpet.

The wheel (300 mm) is in the hand from the start, as in the film, held by its tyre and turned away by 25 degrees; its axle (12.7 mm, 36 mm out of the hub) goes level into the leg's hole, which the wheel hides, until the hub
sits against the leg. The other wheel is on already.
Sizes from three pictures, wheel taken as 300 mm: about 5 to 10 %. Guesses: the hole is blind, 37 mm deep; play of the axle .4 mm on each side with chamfers of .5 and 1 mm (plug-in axles of this kind have less play), height of the leg over the plate, weight of the wheel 1.4 kg,
friction (steel's for the whole wheel: the tyre is rubber, the axle steel). The trolley is fixed: with its scanner it weighs over 20 kg. The lever that locks the axle afterwards is not part of the task.
Path: ours. No gripper path exists.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

HOLE_Z, HUB, AXLE = .235, .047, .036                      # as in models/trolley_and_umbrella.py
FIRST, TURN = (-.130, -.230, .420), 25.                  # where the wheel's middle is at the start, and how far it is turned
a = np.radians(TURN)

scene = dict(
    title='Push the axle of the big wheel into the hole in the inner side of the white leg until the hub of the wheel sits against the leg, and let go of the wheel', task='trolley_wheel', exposure=1.1, holding=.0434, floor=0., clearance=.4,
    objects=[
        dict(name='wheel', model='trolley_wheel', at=list(FIRST), yaw=TURN, **loose('metal', 1.4)),
        dict(name='trolley', model='trolley', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.4, y0=-2.4, y1=2.0, floor='grey', back='white', left='white')), at=[0, 0, -.001]),
    ],
    views=[dict(eye=(.60, -.70, .95), target=(-.05, 0, .25), fov=50), dict(eye=(-.75, -.60, .85), target=(-.05, 0, .25), fov=50)],
)


def success(r):
    R, p = r.frame('wheel')
    tip, hub = p+R @ [HUB+AXLE, 0, 0], p+R @ [HUB, 0, 0]
    return dict(in_the_hole=np.hypot(tip[1], tip[2]-HOLE_Z) < .003 and .5 < R[0, 0], sits_against_the_leg=-.003 < hub[0] < .002, still=r.speed('wheel') < .03,
                released=np.linalg.norm(r.points('wheel', 'hand'), axis=1).min() > .03 or r.released('wheel', hands=('hand',), clearance=.002), gap_mm=-1e3*hub[0], tip_off_mm=1e3*np.hypot(tip[1], tip[2]-HOLE_Z))
