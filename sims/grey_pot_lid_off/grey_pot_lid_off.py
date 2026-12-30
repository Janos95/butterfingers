"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-07/Sun_May__7_16%3A37%3A17_2023/recordings/MP4/23897859.mp4 | 0–1.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the black lid off the small grey pot by its knob and put it on the table. Recording: DROID ILIAD+sbd7d2c6+2023-05-07-16h-37m-17s (7.2 s, a person teleoperates a Franka, CC-BY 4.0).

3.3 s: the jaws close on the round knob (31 mm) and shove the pot 15 mm away while they close; 4.2 s: the lid is lifted 15 cm, carried 18 cm away from the arm and to its left, let go 4 cm above the table at 6.1 s.
Measured in both room cameras (outline on the arm in three frames each): the pot's rim and foot and the lid's edge as circles before, during and after the grip (rim r 61.4, foot r 60, lid r 63 mm, 0.5 to 3 px),
the knob's top 25 mm over the lid's edge. The pot stood 2 mm apart in the pictures before and after the shove across the jaws' line, its place here is between the two. Crate, tray, wire box, spoon, tape and the
bench's corner by single points (1 to 2 cm). In the video the lid ends with its middle at (.502, .278), here at (.515, .287).
Guesses: weights (pot .26, lid .11 kg), friction by material. The smoked lid is drawn solid and black; the marker in the pot is one piece with it; the cutlery in the tray is fixed and simplified;
behind the bench a black curtain, an orange sofa and a plain lab in place of the real one."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0960                                              # the yellow bench
POT = (.3976, .1370)


def bench(x, y):                                          # the bench's own directions, from its corner beside the arm
    a = np.radians(16.3)
    return [.232+x*np.cos(a)-y*np.sin(a), .336+x*np.sin(a)+y*np.cos(a)]


scene = dict(
    title='Take the black lid off the grey pot and put it on the table', task='grey_pot_lid_off', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.031, full=True, points=.005))),
    objects=[
        dict(name='room', model='bench_room', at=[*bench(0, 0), TOP], yaw=16.3),
        dict(name='pot', model='cutlery_grey_pot', at=[*POT, TOP+.0002], yaw=5., **loose('metal', .26)),
        dict(name='lid', model='round_black_lid', at=[*POT, TOP+.0540], **loose('plastic', .11)),
        dict(name='crate', model='cutlery_crate', at=[.843, -.060, TOP+.0014], yaw=63.6),
        dict(name='pen_box', model='black_pen_box', at=[.575, -.415, TOP+.0014], yaw=83.),
        dict(name='blue_spoon', model='blue_spoon', at=[.470, -.196, TOP+.0012], yaw=-44.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    back=-.003, views=views('grey_pot_lid_off'),   # the Franka reaches 3 mm lower than the recorded hand: its shorter pads then have the whole knob (32 of 32 a little off instead of 21)
)


def success(r):
    lid, pot = r.points('lid'), r.frame('pot')[1]
    gap = np.linalg.norm(r.frame('lid')[1][:2]-pot[:2])
    return dict(on_table=-.003 < lid[:, 2].min()-TOP < .004, flat=not 6 <= r.tilt('lid') <= 135, beside_pot=gap > .115, was_on_pot=np.linalg.norm((r.track('lid')[0]-r.track('pot')[0])[:2]) < .02,
                put_down=r.falls('lid') < 1.3, still=max(r.speed('lid'), r.speed('pot')) < .03, pot_stands=r.tilt('pot') < 30 and np.linalg.norm(pot-r.frame('pot', 0)[1]) < .06,
                released=np.linalg.norm(lid-r.frame('hand')[1], axis=1).min() > .03, gap_mm=1e3*gap)
