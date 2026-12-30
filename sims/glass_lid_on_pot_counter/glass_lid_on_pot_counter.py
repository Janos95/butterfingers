"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-21/Wed_Jun_21_19%3A48%3A36_2023/recordings/MP4/20540549.mp4 | 0–4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid, which lies on the counter beside the black pot, by its knob and put it on the pot. Recording: DROID REAL+de601749+2023-06-21-19h-48m-36s (17 s; a person teleoperates a Franka, CC-BY 4.0).

The pot and the lid are those of black_pot_lid_on, the kitchen that of wide_pan_pull.
Measured: counter, pot, lid and knob at both ends as circles in both room cameras (1 to 2 px); the counter's front edge gives the kitchen's direction.
The counter leans in the arm's frame: it falls by 16 mm per metre along y (feet of roll, pot and jug and the plate's rim, 66 cm apart), given to `droid path`.
The hand comes down 6 mm beside the pot's middle with the lid 5 degrees askew, the ring catches inside the wall and takes the pot 16 mm along before it seats, as in the video (15 mm).
The pot stands 1.9 mm from its circle (pose fit: the middle of 29 of 37 places within 6 mm that pass).
Guessed: weights (pot 1.2 kg, lid .55 kg), the play of the ring in the pot (3.2 mm all round), glass drawn as pale plastic. The ring reaches 8.5 mm below the band here (5.5 in black_pot_lid_on, where no
picture shows it either): with 5.5 it slides over the wall instead of taking the pot along."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.104

scene = dict(
    title='Take the glass lid off the counter and put it on the black pot', task='glass_lid_on_pot_counter', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0455, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='grey_kitchen', at=[-.2479, .0955, TOP-.098], yaw=-19.6),
        dict(name='back', model='vitamins_back', at=[-.2479, .0955, TOP], yaw=-19.6),
        dict(name='stand', model=('black_cart', dict(ground=-1.012)), at=[0, 0, 0]),
        dict(name='things', model='counter_lid', at=[0, 0, TOP]),
        dict(name='pot', model='black_pot', at=[.4411, -.2155, TOP+.0002], yaw=80, **loose('metal', 1.2)),
        dict(name='lid', model=('pot_towels_lid', dict(low=.0085)), at=[.5460, .0565, TOP+.0087], **loose('plastic', .55)),
    ],
    views=views('glass_lid_on_pot_counter'), then=dict(seconds=1., move=[0, 0, .05]), clearance=3.2,
)


def success(r):
    lid, pot, start = r.frame('lid')[1], r.frame('pot')[1], r.frame('lid', 0)[1]
    p = r.track('pot')
    return dict(lid_on_pot=np.linalg.norm((lid-pot)[:2]) < .006, seated=abs(lid[2]-pot[2]-.1055) < .003 and r.tilt('lid') < 3, was_beside=np.linalg.norm((start-pot)[:2]) > .15,
                pot_stands=r.tilt('pot') < 30 and np.linalg.norm(p[-1]-p[0]) < .06, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('lid') < 1.,
                still=r.speed('lid') < .03, pot_moved_mm=1e3*np.linalg.norm(p[-1]-p[0]))
