"""Source: https://epic-kitchens.github.io/2024 (dataset) | 1:24–1:31 | Licence: CC BY-NC 4.0

Put the filter cap onto the upturned AeroPress and turn it until it locks. EPIC-KITCHENS-100 P04_114, 1:24 to 1:31 (CC BY-NC 4.0, NON-COMMERCIAL).

The coffee maker stands on its plunger on the hob, open end up, as in the film. Its rim carries five lugs, the cap (72 mm) five more inside its skirt, seen by no camera once
the cap is near: it goes down only within 4 degrees of every 72nd degree, then turns about 43 degrees clockwise under the lugs to a stop. In any other place it lies 5.6 mm too
high and looks closed. Play .5 mm all round and .5 mm up and down.
GUESSED: the lugs and stops (the film shows them only in passing), sizes from what is known of the product.
STAND-INS: the coffee maker is fixed to the hob (in the film the other hand holds it), the coffee is a solid disc.
CHECKED: the Franka path passes, also with rests of 10 s, overflow 0; entry 50 and 40 degrees fail, 58 +- 4 pass; turned only to 30 degrees fails; nothing, open hand, fist and
four ways 20 mm aside fail; with .5 to 3 mm of error 10 of 16 pass.
"""
import numpy as np

from engine.materials import loose

RIM = .205                                                # height of the coffee maker's open end

scene = dict(
    title='Fasten the black filter cap on the open end of the upturned coffee maker: all the way down and turned clockwise as far as it goes, so that it is locked', task='press_cap_on', exposure=1.,
    objects=[
        dict(name='cap', model='press_cap', at=[-.235, -.095, .0056], yaw=17, **loose('plastic', .015)),
        dict(name='press', model='aeropress', at=[0, 0, .0002], yaw=0),
        dict(name='cooker', model='steel_rice_cooker', at=[.245, .165, .0002]),
        dict(name='kettle', model='steel_kettle', at=[-.33, .17, -.0028], yaw=-60),
        dict(name='top', model='kitchen_top', at=[0, 0, 0]),
        dict(name='room', model=('loft', dict(x0=-2.4, x1=2.2, y0=-2.6, y1=1.7, floor='planks', back='white', left='white')), at=[0, 0, -.905]),
    ],
    views=[dict(eye=(.16, -.50, .52), target=(-.09, .0, .10), fov=50), dict(eye=(.36, -.30, .30), target=(-.02, -.01, .15), fov=42)],
)


def success(r):
    R, p = r.frame('cap')
    lean = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    turn = np.degrees(np.arctan2(R[1, 0], R[0, 0])) % 72      # 58: in the gap between two lugs; 15: against the stop
    high = p[2]-.0002-RIM
    return dict(down=-.0006 < high < .0011, upright=lean < 1.2, centred=np.hypot(*p[:2]) < .0015, turned=11 < turn < 28, still=r.speed('cap') < .02, let_go=np.linalg.norm(r.points('cap')-r.frame('hand')[1], axis=1).min() > .03,
                high_mm=1e3*high, turn_deg=turn, off_mm=1e3*np.hypot(*p[:2]))
