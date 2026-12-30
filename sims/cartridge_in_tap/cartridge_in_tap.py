"""Source: https://www.youtube.com/watch?v=chnBmWqY2VM | 136–150 s | Licence: CC BY

Push the black cartridge into the round opening at the side of a kitchen tap and turn it until its pins drop in. YouTube chnBmWqY2VM, 136 to 150 s (CC BY).

The cartridge (35 mm across, 30 long, metal stem) goes level into a bore with .3 mm of room on every side. On its rear face stand three pins, 3 mm thick and 2 long;
they drop into three holes of 3.5 mm at the dark bottom of the bore, at one turn only (about 1.5 degrees to either side). Any other way it stands 2 mm proud, with the rear face, pins and holes out of everybody's sight.

Measured in small pictures of the film (the film itself could not be fetched): body 35 across, 30 long, pins 2 long and about 3 thick at -11, 0 and +11 mm across; tube 46, housing 43, its axis 62 above the counter. The whole
length of 57 is a shop's number. Guesses: play in the bore and at the pins (.3 and .25 mm), on which side the pins stand, ports, depth of the bore behind the rim (38), weight, friction.
STAND-IN: the rubber seals do not press back (in the film the hand works against them), the stem is stiff in the body, turned 12 degrees against it (the real one is the tap's lever and turns). Left out: the brass nut that follows, the sink.
Tried 27 December: up to .7 degrees wrong and 1 mm beside pass, 2 degrees wrong ends 1.7 to 2 mm proud and looks finished; from 6 or 12 degrees wrong, turning on while pressing finds the holes.
THE PATH IS OURS: the film shows bare hands.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS

BOTTOM, HEIGHT, STEM = -.012, .062, 12.                  # bottom of the bore and its height (as in models/stool_fasteners.py), turn of the stem in the body
DEEP = .0485                                             # rear face below the hand's middle: the tips end 1 mm before the rim when the cartridge is home
try:
    hand = np.load(SIMS/'cartridge_in_tap/cartridge_in_tap.npz')['initial_hand'].astype(float)
except FileNotFoundError:
    hand = np.r_[-.02, -.28, .26, 0, 0, 0, 1]
R = quat_mat(hand[3:7]); a = np.radians(STEM)
B = R@np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])

scene = dict(
    title='Push the black cartridge, pins first, into the round opening at the side of the tap and turn it until the pins at its back drop into their holes and it is in all the way, then let go of it',
    task='cartridge_in_tap', exposure=.8, holding=.010, clearance=.3,
    objects=[
        dict(name='cartridge', model='tap_cartridge', at=(hand[:3]-DEEP*R[:, 2]).tolist(), quat=mat_quat(B).tolist(), **loose('plastic', .070)),
        dict(name='tap', model='tap', at=[0, 0, .0001]),
        dict(name='table', model=('stool_plain_table', dict(size=(.74, .8), top=(.80, .79, .77), rough=.35)), at=[0, .12, 0]),
        dict(name='room', model='plain_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(.30, -.33, .27), target=(-.01, -.07, .08), fov=45), dict(eye=(.10, -.42, .14), target=(0, -.02, .065), fov=30)],
)


def success(r):
    p = r.track('cartridge')[-1]; q = r.local(p, 'tap')
    proud = BOTTOM-q[1]                          # how far the rear face stands before the bottom
    return dict(in_the_bore=bool(np.hypot(q[0], q[2]-HEIGHT) < .002), all_the_way=bool(abs(proud) < .0008), still=r.speed('cartridge') < .03,
                released=np.linalg.norm(r.points('cartridge', 'hand'), axis=1).min() > .01, proud_mm=1e3*proud)
