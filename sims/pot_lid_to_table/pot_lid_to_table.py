"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-07-15/Sat_Jul_15_14%3A01%3A41_2023/recordings/MP4/20540549.mp4 | 0–2.367 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid off the black pot and put it on the table. Recording: DROID REAL+b04f2af4+2023-07-15-14h-01m-41s (a person teleoperates a Franka, CC-BY 4.0).

The low black pot of lid_on_pot_p18 with its lid on, on the same round table under a checked cloth, 50 minutes earlier and 13 cm higher. The jaws close on the lid's knob from above (5 s, 46 mm), lift the lid 10 cm,
carry it over the pot's rim to the arm's right and lay it on the cloth between pot and arm (open at 9.2 s).
Measured in both room cameras: the ring of the lid on the pot as a circle (half of 700 edge points within 1.5 px), the edge of the table as a circle at the height that the pot gives (3 px; the cloth folds there), nine white checks
of the cloth, the rim of the red bowl (1 px), the foot of the jug. Pot, lid and room are the models of lid_on_pot_p18.
Guesses: weights (pot 1.1 kg, lid .5 kg), the height of the towels. Not as in the video: the renderer has no glass, so the lid is pale and solid; a grey shaker, a paper cup, a spoon and a green bottle that lie at the far
side, and the persons beside the table are left out.
Rule: the lid lies flat on the cloth, its knob up, not over the pot and not leaning on it, let go; pot, bowl and jug stay.
"""
import numpy as np

from engine.materials import loose
from models.scenes.round_table import Room

R = Room((.7065, .0090), -.0370, -18.6, (.4920, .2600), r=.457, check=.0425)
POT = (.6316, .0532)

scene = R.scene('pot_lid_to_table', 'Take the glass lid off the black pot and put it on the table', .0460, [
    dict(name='lid', model='glass_pot_lid', at=R.at(*POT, .1044), **loose('plastic', .50)),
    dict(name='pot', model='gingham_black_pot', at=R.at(*POT, .0002), yaw=96, **loose('metal', 1.1)),
    dict(name='bowl', model=('cafe_red_bowl', dict(r=.0821, height=.0555)), at=R.at(.9359, .1082, .0002), **loose('plastic', .30)),
    dict(name='jug', model=('measuring_jug', dict(r=(.0360, .0460), height=.098)), at=R.at(.864, -.044, .0002), yaw=-60, **loose('plastic', .11)),
    dict(name='towels', model=('white_towel', dict(size=(.215, .165), low=.030, high=.058, stripes=False)), at=R.at(.880, -.295), yaw=-12),
], room='whiteboard_room')
scene['arm']['hand'][1]['points'] = .005                 # the knob is smooth: mesh points on the pads too
next(o for o in scene['objects'] if o['name'] == 'table')['model'][1]['ground'] = -.861


def success(r):
    lid, pot, p = r.frame('lid')[1], r.frame('pot')[1], r.points('lid')
    aside = float(np.linalg.norm((lid-pot)[:2]))
    return dict(on_table=-.004 < p[:, 2].min()-R.top < .006, flat=not 4 <= r.tilt('lid') <= 135, beside_pot=aside > .225, put_down=r.falls('lid') < 1., still=r.speed('lid') < .03,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, pot_stays=np.linalg.norm(pot-r.frame('pot', 0)[1]) < .06 and r.tilt('pot') < 30,
                others_stay=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('bowl', 'jug')),
                aside_mm=1e3*aside, up_mm=1e3*(lid[2]-R.top))
