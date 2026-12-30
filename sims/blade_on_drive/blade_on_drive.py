"""Source: https://hd-epic.github.io/ (dataset) | 537–540.5 s | Licence: CC BY-NC 4.0

Put the knife of a food processor over the drive in the middle of its bowl and turn it until it drops to its seat.

Recording: HD-EPIC P01-20240204-121042, 537 to 540.5 s (CC BY-NC 4.0, NON-COMMERCIAL). World: the worktop, z = 0; the axis of the bowl is x = y = 0; the tiled wall is behind (+y), the person stands at -y.
Measured with the published camera poses in four pictures (+-2 mm; wall tiles come out 203 x 102): rim of the bowl 178 across and 307 above the worktop, its floor 105 lower, a clear chimney 29 across that ends 44 below
the rim, the black drive above it, its steel pin 13 above the rim; hub 104 high, neck 16, foot 72, blades about 144 from tip to tip.
NOT SEEN, so guessed: the inside of the hub. That it fits at some angles only shows in the film (it stops, the hand turns it to the right, it drops) and in another one (P01-20240203-132119, 729 s: two tries fail). Four ribs and
.4 mm of play on every side are a guess, weights and friction too. The hub turned wrongly stands 15 mm too high on the ribs, and the steel pin stays inside its neck.
The knife is in the hand from the start, as in the film. THE PATH IS OURS (hands only in the film).
"""
import numpy as np

from engine.materials import loose

SEAT = .210                                              # the hub's foot when it sits: RIM-HUB in models/processor_blade.py
START, TURN = (.030, -.150, .400), 40.                   # the hub's foot at the start, and how far it is turned (degrees) from the nearest angle that fits

scene = dict(
    title='Put the knife of the food processor over the black drive in the middle of the bowl and turn it until it drops all the way down onto its seat, then let go of it',
    task='blade_on_drive', exposure=.5, holding=.0164, clearance=.4,
    objects=[
        dict(name='blade', model='processor_blade', at=list(START), yaw=TURN, **loose('plastic', .13)),
        dict(name='processor', model='black_processor', at=[0, 0, .0001], **loose('rubber', 3.0)),
        dict(name='disc', model='processor_disc', at=[.190, .010, .0001], **loose('plastic', .10)),
        dict(name='food_bin', model='food_bin', at=[-.375, .060, .0001]),
        dict(name='kitchen', model='narrow_kitchen', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.10, -.48, .72), target=(0, 0, .26), fov=50), dict(eye=(.45, -.30, .60), target=(0, 0, .25), fov=45)],
)


def success(r):
    p = r.local(r.track('blade')[-1][:3], 'processor')
    return dict(all_the_way_down=abs(p[2]-SEAT) < .002 and np.hypot(p[0], p[1]) < .003, upright=r.tilt('blade') < 2, processor_stands=r.tilt('processor') < 3, still=r.speed('blade') < .03,
                released=np.linalg.norm(r.points('blade', 'hand'), axis=1).min() > .03, too_high_mm=1e3*(p[2]-SEAT))
