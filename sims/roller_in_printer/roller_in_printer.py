"""Source: https://www.youtube.com/watch?v=yUvwojNCfz8 | 28–48 s | Licence: CC BY

Press the paper roller into its holder in the laser printer until it clicks on both sides. YouTube yUvwojNCfz8, 28 to 48 s (CC BY).

The person brings the half roller in, its lower pins go into the slanting grooves of the two white side plates, then the thumb pushes the other side down until its pins snap under two springy hooks.
Measured in the film (606 x 1080 lines, .063 to .095 mm a pixel) relative to the rubber's width, which is assumed to be 24 mm (a thumb nail beside it says 20 to 24): rubber radius 16, core 26 long, pins 2.6 thick, 18.5 apart and 30.8 over their ends,
rings of 30 mm, grooves 3.6 to 3.8 wide. So everything may be 10 % off, all alike. How the parts turn follows from the pins' distance in the picture before and after. NOT seen, so assumed: the hooks (acetal, 10 x 2.2 x 1.2 mm, .9 mm nose: about
3 N each to bend them away; STAND-IN: stiff pieces on sprung hinges), the seat behind, the play along the shaft (1 mm in all). STAND-IN: the printer round the bay is a plain box, its upper part set back so that the hand has room. Path ours.
"""
import numpy as np

from engine.materials import loose

H = .095                                                 # height of the shaft
R_OUT, PIN, PIN_R, PIN_END, VIEW = .0160, (.00925, .0084), .0013, .0154, np.radians(40.)      # as in models/clips_and_printer.py
UP = .0085                                               # the pads' middle above the shaft when they hold the roller
START, TILT = (.02, -.075, .085), 25.                    # the roller at the start, from its place in the holder, and how far its back is up


def tilt(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def hook(x):
    """A springy hook beside the back seat: its nose reaches .9 mm over the pin."""
    return dict(name=f'hook_{"right" if x > 0 else "left"}', model='roller_hook', at=[x, .01135, H+.0040], joints={'hook': dict(mass=.0005, friction=0., damping=2e-5, mu=.2, stiffness=.11, rest=0.)})


scene = dict(
    title='Fit the grey rubber roller between the two white plates in the printer, with all four pins seated and both sides clipped in. Let go.',
    task='roller_in_printer', exposure=.8, holding=.0308, start_over='path first',
    objects=[
        dict(name='roller', model='grey_roller', at=[START[0], START[1], H+START[2]], quat=[float(np.sin(np.radians(TILT)/2)), 0, 0, float(np.cos(np.radians(TILT)/2))], **loose('rubber', .011, glide=.25)),
        dict(name='holder', model='white_holder', at=[0, 0, H]),
        hook(-.0147), hook(.0147),
        dict(name='printer', model='laser_printer', at=[0, 0, H]),
        dict(name='table', model=('table_round', dict(radius=.62)), at=[0, .05, -.0001]),
        dict(name='room', model='round_table_room', at=[0, .05, 0]),
    ],
    views=[dict(eye=(.10, -.22, .30), target=(0, 0, .095), fov=45), dict(eye=(.30, -.30, .35), target=(0, .02, .10), fov=45)],
)


def success(r):
    R, o = r.frame('roller')
    pins = {f'{b}_{a}': R @ np.array([x*PIN_END, y*PIN[0], PIN[1]])+o-np.array([0, 0, H]) for a, x in (('left', -1), ('right', 1)) for b, y in (('front', -1), ('back', 1))}
    off = {k: np.hypot(v[1]-(-1 if k[0] == 'f' else 1)*PIN[0], v[2]-PIN[1]) for k, v in pins.items()}
    return dict(**{k: v < .0008 for k, v in off.items()}, between_the_plates=abs(o[0]) < .0010, still=r.speed('roller') < .02, released=np.linalg.norm(r.points('roller', 'hand'), axis=1).min() > .03, off_mm=1e3*max(off.values()), tilt=r.tilt('roller'))
