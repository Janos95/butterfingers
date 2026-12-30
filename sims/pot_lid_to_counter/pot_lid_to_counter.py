"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-09/Fri_Jun__9_12%3A48%3A04_2023/recordings/MP4/20540549.mp4 | 0–3.383 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the lid off the black pot and lay it on the bare counter. Recording: DROID REAL+de601749+2023-06-09-12h-48m-04s (a person teleoperates a Franka, CC-BY 4.0).

The jaws take the lid's knob (45 mm) at 7.5 s, lift the lid off the pot, carry it 43 cm along the counter and lay it down flat at 13.3 s.

Measured: both room cameras fitted together over 13 points; lid before and after and the pot's rim as circles in both pictures (1 to 1.4 px); counter, wall things, towels, paper roll,
plastic bowl and cover: triangulated points and points on the counter's plane. The kitchen is that of pot_off_towel, 17 minutes earlier; the arm's table stood 3 cm lower against the counter.
The lid comes to lie 3 mm from its place in the video.
The recording ends as the jaws open; the last 1.2 s, in which the hand rises 6 cm, are not in it.
Guesses: weights (lid .55 kg, pot .85), friction, the ring under the lid and its play in the pot (3.2 mm all round).
Not as in the video: the lid, the plastic bowl and its cover are drawn solid and pale (our pictures know no glass); towels are stiff flat pieces; the paper roll lies on the counter beside the plate, not on its edge.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, loose
from engine.success import settled

TOP = -.0806
LENS = [.0371, -.0755, .1386, -.0022, .9855, .1697, -.0069], 366.8, 0.      # the wrist camera of black_pot_lid_on, the same arm
POT = (.6712, .3018)


scene = dict(
    title='Take the lid off the black pot and lay it on the bare counter', task='pot_lid_to_counter', exposure=.2, arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.046, full=True))),
    objects=[
        dict(name='pot', model='rim_pot', at=[*POT, TOP+.0004], yaw=100., **loose('metal', .85)),
        dict(name='lid', model='pot_towels_lid', at=[*POT, TOP+.0004+.1005+.0003], yaw=0., **loose('plastic', .55)),
        dict(name='towel', model=('red_towel', dict(noon=True)), at=[.0047, -.0019, TOP+.0001], friction=MU['cloth']),
        dict(name='kitchen', model='grey_kitchen', at=[-.0824, -.2464, TOP-.098], yaw=5.55),
        dict(name='things', model=('grey_counter_things', dict(noon=True)), at=[.0047, -.0019, TOP], yaw=-.15),
        dict(name='stand', model=('black_cart', dict(ground=TOP-.098-.81+.0002)), at=[0, 0, 0]),
    ],
    views=views('pot_lid_to_counter'), then=dict(seconds=1.2, move=[0, 0, .06]),
)


def success(r):
    lid, pot = r.track('lid'), r.track('pot')
    low = r.points('lid')[:, 2].min()-TOP
    return dict(lid_beside_pot=np.linalg.norm((lid[-1]-pot[-1])[:2]) > .27, on_counter=-.003 < low < .006 and settled(r, 'lid'), pot_stands=r.tilt('pot') < 30 and np.linalg.norm(pot[-1]-pot[0]) < .06,
                released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .03, x=lid[-1][0], y=lid[-1][1], pot_mm=1e3*np.linalg.norm(pot[-1]-pot[0]))
