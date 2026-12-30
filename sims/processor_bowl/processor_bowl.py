"""Source: https://hd-epic.github.io/ (dataset) | 449–452 s | Licence: CC BY-NC 4.0

put the clear bowl onto the food processor and turn it until it locks. HD-EPIC P01-20240204-121042, 449-452 s (CC BY-NC 4.0, NON-COMMERCIAL).

In the film a person sets the bowl over the shaft, turns it about 45 degrees to the left until its lugs drop into their slots, then to the right until it stops. There the bowl is in the hand from the start; here it stands on the counter.
HIDDEN: the four lugs under the bowl's floor and the ones on the block; the floor covers them, the wrist camera sees the bowl from above. Nothing gives way if it is not turned: the bowl looks right and is loose.
Measured in one head frame at the block's known size (+-5 %): block 186 wide, deck 145 high, step 112 wide and 14 high, shaft tip 137 over the deck; bowl 177 across, 118 high, its inner tube 36 across.
Gaps: 1.5 mm between shaft and tube (radius), .6 mm over the lugs, about 1.5 mm beside them. GUESSED: that there are four equal lugs of 30 degrees that stand out 5 mm (one can go in at four turns), the gaps, weights and frictions.
Left out: the cable, the microwave and the scale next to it, the blade that the other hand holds. PATH: our own, not the person's: by the tube from above, let go 12 mm over the seat (the palm meets the shaft's tip), then turn by the handle.
"""
import numpy as np

LEDGE = .060
BASE, BOWL = (-.06, .36), (.20, .06)

scene = dict(
    title='Set the clear bowl on the food processor, down over its shaft, and turn it clockwise (seen from above) until it stops, so that it is locked on', task='processor_bowl', exposure=.5, clearance=1.2,
    objects=[
        dict(name='bowl', model='clear_bowl', at=[*BOWL, .0002], yaw=20., mass=.40, friction=.25, roll=.0005),
        dict(name='processor', model='wide_processor', at=[*BASE, LEDGE+.0002], yaw=0., mass=2.4, friction=.25, roll=.0005, glide=.8),
        dict(name='glass', model='processor_glass', at=[.115, .32, LEDGE+.0002], mass=.26, friction=.4, roll=.0005),
        dict(name='cocoa', model='cocoa', at=[.205, .345, LEDGE+.0002], mass=.16, friction=.3, roll=.0005),
        dict(name='mandarin', model='mandarin', at=[-.205, .41, LEDGE+.0002], mass=.09, friction=.4, roll=.002),
        dict(name='counter', model='wooden_counter', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.2, x1=2.2, y0=-2.4, y1=1.6, floor='planks', back='white', left='white')), at=[0, 0, -.88]),
    ],
    views=[dict(eye=(.45, -.55, .80), target=(.05, .25, .12), fov=50), dict(eye=(-.50, -.20, .65), target=(-.03, .33, .16), fov=45)],
)


def success(r):
    R, t = r.frame('processor')
    q, p = r.frame('bowl')
    x, y, z = r.local(p, 'processor')
    h = R.T @ q[:, 0]                                    # the way of the handle, seen from the block
    turned = (np.degrees(np.arctan2(h[1], h[0]))+10+45) % 90-45         # 0: each lug of the bowl right under one of the block's (they are 28 and 30 degrees long); 45: between them, free to be lifted out; the stops are at -2.5
    return dict(seated=abs(z-.145) < .0015 and np.hypot(x, y) < .003 and r.tilt('bowl') < 1., locked=abs(turned) < 10, stands=r.tilt('processor') < 2,
                others=max(r.tilt('glass'), r.tilt('cocoa')) < 10, still=r.speed('bowl') < .03, released=np.linalg.norm(r.points('bowl', 'hand'), axis=1).min() > .03,
                turned_deg=float(turned), high_mm=1e3*(z-.145), off_mm=1e3*np.hypot(x, y))
