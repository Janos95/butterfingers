"""Source: https://holoassist.github.io/ (dataset) | 420–425.5 s | Licence: CDLA-Permissive-2.0

Put the last lens cap into the free hollow of the case's foam.

Recording: HoloAssist R115-10Aug-Navvis-Part1, 420 to 425.5 s (CDLA-Permissive-2.0). Bare hands: no recorded path, THE PATH IS OURS. The person holds the cap by its rim from the start, sets it over the free hollow
at the back of the case, five others are taken, and presses it down with the flat hand.

Sizes from the pictures, all from one length: the cap is taken as 76 mm across (a hand's width beside it, a lens of 75 mm). Hollow as wide as the cap (+-1.5 mm), about 6 mm deep, so that 16 mm of the cap stand out;
neighbours 122 mm to the side; plate, ledge and walls +-1 cm.
STAND-INS: the foam is stiff here, so the hollow has .6 mm of play all round and a rounded edge of 1.5 mm, where the real one gives way a little and holds the cap; the five other caps are fixed.
Checks (Franka): the path passes, and with 10 s of rest at three moments; doing nothing, 6 shifts by 25 mm and 32 random tries (up to 15 mm and 8 degrees off) fail; 16 of 16 with the hand 1 mm off pass.
"""
import numpy as np

from engine.materials import loose

SEATS = [(-.122, -.074), (.122, -.074), (0, -.105), (-.157, -.195), (.157, -.195)]       # as in models/case_and_fittings.py
PLATE, DEEP, CAP, TALL = .100, .006, .038, .022
LEAN, LIFT = 25., .0135                                   # at the start the hand leans; from the cap's foot to the middle of the pads

a = np.radians(LEAN)
start = np.array([-.02, -.15, .34])                       # middle of the pads
back = np.array([0, -np.sin(a), np.cos(a)])               # from the finger tips to the hand
scene = dict(
    title="Put the black lens cap into the free round hollow in the case's foam, so that it lies flat on the hollow's floor like the five others, and let go of it", task='cap_in_case_foam', exposure=1.0, holding=.076, clearance=.6,
    objects=[
        dict(name='cap', model='black_cap', at=(start-LIFT*back).tolist(), quat=[float(np.sin(a/2)), 0, 0, float(np.cos(a/2))], **loose('plastic', .028)),
        dict(name='case', model='cap_case', at=[0, 0, 0]),
        *[dict(name=f'other_{i}', model='black_cap', at=[x, y, PLATE-DEEP+.0001], yaw=w) for i, ((x, y), w) in enumerate(zip(SEATS, (-35, 170, 65, 160, -25)))],
        dict(name='room', model=('case_room', dict(back=.55)), at=[0, 0, -.0005]),
    ],
    views=[dict(eye=(.55, -.45, .75), target=(0, -.05, .1), fov=45), dict(eye=(-.35, -.35, .50), target=(0, -.02, .1), fov=40)],
)


def success(r):
    x, y, z = r.local(r.frame('cap')[1], 'case')          # middle of its foot
    off, high = np.hypot(x, y), z-(PLATE-DEEP)
    # in the hollow its middle can be .6 mm off; on the rim it stands 6 mm higher or leans by 4 degrees and more
    return dict(in_hollow=bool(off < .002), on_the_floor=bool(abs(high) < .0012), flat=bool(r.tilt('cap') < 1.5), still=bool(r.speed('cap') < .02),
                released=bool(np.linalg.norm(r.frame('hand')[1]-r.frame('cap')[1]-[0, 0, .011]) > .05), off_mm=1e3*off, high_mm=1e3*high, tilt_deg=r.tilt('cap'))
