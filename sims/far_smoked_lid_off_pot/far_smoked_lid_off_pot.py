"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-06-23/Fri_Jun_23_20%3A34%3A30_2023/recordings/MP4/25455306.mp4 | 0–3.73 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the smoked lid with the grey strap off the black toy pot and lay it on the white counter. Recording: DROID PennPAL+acda9df3+2023-06-23-20h-34m-30s (16 s; a person teleoperates a Franka, CC-BY 4.0), the recorded path unedited.

The hand starts in front of the counter with stove and pots outside of its first wrist picture, comes to the black pot beside the hob, shuts its jaws on the lid's strap (8.7 to 9.6 s), lifts the lid, carries it about 12 cm away from the hob and towards the arm and lets go (11.4 to 12 s).
The training start stands on the far side of the pot (first place in `work`), where the hand neither sees the lid nor hides it from the outside camera.

Measured with both room cameras: the hob's corners (rays pass within 0.3 and 2 mm), its knobs, the counter's edges, the wall, both pots, sauce bottles, cupboards and hood by single clicks on known planes. The black pot is the one of black_pot_turn_around,
recorded half an hour later (rim 111 mm, 80 mm high); the lid is the smoked one of the other sims of these toys (toy_lid). The counter, splash and hob look as in specked_kitchen.
Guessed: weights, the room behind the arm, the ring on the hob. Left out: camera arms, whisk, the green board on the arm's table. Fixed: everything but lid and pot; the purple ball is part of the pot, the slice of melon part of the teal one.
The lid is drawn dark and solid, the real one lets light through. In the video the lid's end lies 3 cm from where it ends here. The jaws grip the lid on 97 % of its way (Franka; recorded hand 87 %), and all the time it is in the air (`tools.grips`)."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.         # the wrist camera of this lab, fitted to a chessboard (clip_on_peg)
TOP = .1025                                              # the counter: the steel frame of the hob, 4 mm higher, from both room cameras (.1055)
POT, HIGH = [.6240, .1610], .0800
E = TOP+.0002

scene = dict(
    title='Take the lid off the black pot and put it on the white counter', task='far_smoked_lid_off_pot', exposure=.3, start_over='path start',
    work=[[.42, .56, TOP+.12], *np.load(Path(__file__).with_name('far_smoked_lid_off_pot.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0140, full=True, points=.005))),
    objects=[
        dict(name='lid', model=('toy_lid', dict(r=.0560)), at=[.6240, .1625, E+HIGH+.0002], yaw=0., **loose('plastic', .045)),
        dict(name='pot', model='filled_pot', at=[*POT, E], yaw=89., **loose('plastic', .120)),
        dict(name='teal_pot', model='melon_pot', at=[.7270, -.0600, TOP+.0062], yaw=28.),
        dict(name='kitchen', model='lab_kitchen', at=[0, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('far_smoked_lid_off_pot'),
)


def success(r):
    p, h, pot = r.points('lid'), r.track('lid'), r.track('pot')
    return dict(on_counter=-.003 < p[:, 2].min()-TOP < .004, flat=not 6 <= r.tilt('lid') <= 135, was_on_pot=np.linalg.norm(h[0][:2]-pot[0][:2]) < .01, beside_pot=np.linalg.norm(h[-1][:2]-pot[-1][:2]) > .105,
                pot_stays=np.linalg.norm(pot[-1]-pot[0]) < .06 and r.tilt('pot') < 30, put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .03, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                pot_moved_mm=1e3*np.linalg.norm(pot[-1]-pot[0]), off_cm=100*np.linalg.norm(h[-1][:2]-(.540, .235)))
