"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-07-20/Thu_Jul_20_13%3A23%3A52_2023/recordings/MP4/20540549.mp4 | 0–2.52 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Carry the white cup past the black pot and put it in front of the pot. Recording: DROID REAL+4f8ca688+2023-07-20-13h-23m-52s (10.7 s, CC-BY 4.0).

4.2 s the jaws close round the narrow part of the cup that stands upside down (38 mm), it is lifted, carried 47 cm past the pot and let go at 8.3 s, 22 cm from the middle of the pot.
Room: round_toaster_lever, the same day; the table's edge and the checks of the cloth were fitted again (4 mm), the cloth lies at -67 mm. Cup, pot, bottle and toaster: foot or corners in both room cameras, 2 to 4 mm.
The replay ends within 3 mm of the real cup.
Guesses: the cup weighs 12 g; bottle 110 g, pot and lid as in the other sims of this table.
The rule: the cup stands on its rim less than 30 cm from the pot, on the arm's side of it, where the outside camera looks from. From half way it is still at the side of the toaster and too far away: fails up to 70 % of the way."""
import numpy as np

from engine.materials import loose, slide
from engine.success import settled
from models.scenes.round_table import Room

R = Room((.672, -.020), -.067, -1.8, (.4783, .0502), check=.042)
POT, CUP = (.6655, -.2340), (.5135, .2045)

scene = R.scene('white_cup_past_pot', 'Put the small white container beside the black pot, on the side nearest the robot arm', .0345, [
    dict(name='cup', model='small_white_cup', at=R.at(*CUP, .0002), **loose('plastic', .012)),
    dict(name='pot', model='gingham_black_pot', at=R.at(*POT, .0002), yaw=97, **loose('metal', 1.1)),
    dict(name='lid', model='glass_pot_lid', at=R.at(*POT, .1043), **loose('metal', .55)),
    dict(name='bottle', model='small_oil_bottle', at=R.at(.4885, .2945, .0002), yaw=46, **loose('plastic', .11)),
    dict(name='toaster', model='gingham_toaster', at=R.at(.728, -.025, .0002), yaw=-3, joints={'lever': slide(.035)}),
])
scene['arm']['hand'][1]['points'] = .005


def success(r):
    c, p = r.frame('cup')[1], r.frame('pot')[1]
    d = (c-p)[:2]                                         # seen from the pot: -x is towards the arm and both cameras
    way = np.linalg.norm(d)
    hand = np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min()
    others = 'pot', 'lid', 'bottle'
    return dict(beside=way < .30, in_front=d[0] < 0 and -.9 < d[1]/abs(d[0]) < .5, rests=settled(r, 'cup') and abs(r.points('cup')[:, 2].min()-R.top) < .004,
                others_stand=all(r.tilt(n) < 30 and np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in others),
                put_down=r.falls('cup') < 1.3, still=r.speed('cup') < .03, hand_clear=hand > .02,
                way_mm=1e3*way, side=d[1]/abs(d[0]), fall=r.falls('cup'), hand_mm=1e3*hand)
