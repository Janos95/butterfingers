"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-07/Thu_Dec__7_23%3A31%3A52_2023/recordings/MP4/23804457.mp4 | about 4.867–7.167 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the roll of yellow tape on the white plate with blue dots. Recording: DROID WEIRD+f1c42455+2023-12-07-23h-31m-52s, from 20.5 s on (a person teleoperates a Franka, CC-BY 4.0).

The counter of red_mug_closer, four hours later. Before 20.5 s the hand looks around and misses the tape twice; that is cut off. It then closes across the roll (1.6 s here, 46 mm), lifts it 14 cm, carries it 25 cm to
the plate and opens 1 cm above it (8 s). The recording ends there with the jaws 67 mm open; the arm then goes up 5 cm.
Measured: rim of the plate and of the tape as circles in both room cameras (1 px), the tape just before the last grip, since the misses had moved it 15 mm; feet of the others; the counter's corner and edges, sink and cupboards from single points in both cameras (1 to 3 cm).
Guesses: masses (tape 30 g, plate 190 g), the dots of the plate. The dishes in the rack are others; soap and a bottle at the far end of the sink are one bottle.
The red cup lies upside down. The Franka's own demonstration is ours, not the recording's: its shorter jaws miss the roll on the recorded way
(the hand path; never retarget this sim).
Rule: the tape's middle is less than 4 cm from the plate's and lies on it, let go; the plate stands and moved less than 6 cm, the red cup stays.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW, CORNER = .0840, -3.0, (.485, .600)              # of the counter: its top, its turn, its front left corner
PLATE, TAPE = (.5822, .2610), (.5625, .0195)

scene = dict(
    title='Put the roll of yellow tape on the white plate with blue dots',
    task='yellow_tape_on_plate', exposure=1.2, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.047, full=True, points=.005))),
    then=dict(seconds=1., move=(0, 0, .05)),
    objects=[
        dict(name='tape', model='yellow_tape', at=[*TAPE, TOP+.0002], **loose('plastic', .03)),
        dict(name='plate', model='dot_plate', at=[*PLATE, TOP+.0002], yaw=30, **loose('glaze', .19)),
        dict(name='cup', model=('measuring_cup', dict(r=.0285, h=.0330, low=.0240, long=.066, cores=0)), at=[.737, .196, TOP+.0332], quat=[.5, .866, 0, 0], **loose('plastic', .032)),
        dict(name='bottle', model='purple_pump_bottle', at=[.925, .320, TOP+.0002], quat=[.7071, 0, .7071, 0], **loose('plastic', .13)),
        dict(name='carafe', model='chemex', at=[1.030, .425, TOP+.0002]),
        dict(name='base', model=('kettle_base', dict(r=.0760)), at=[.940, .185, TOP+.0002]),
        dict(name='rack', model=('wicker_dish_rack', dict(lx=.230, ly=.370, h=.10)), at=[.925, -.145, TOP+.0002], yaw=-14),
        dict(name='kitchen', model='dark_kitchen', at=[*CORNER, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.90)), at=[0, 0, 0]),
    ],
    views=views('yellow_tape_on_plate'),
)


def success(r):
    a, p, q = r.frame('tape')[1], r.frame('plate')[1], r.points('tape')
    return dict(on_plate=np.linalg.norm((a-p)[:2]) < .040 and .002 < q[:, 2].min()-p[2] < .026, plate_stands=r.tilt('plate') < 30 and abs(p[2]-TOP) < .06,
                plate_stays=np.linalg.norm((p-r.frame('plate', 0)[1])[:2]) < .06, put_down=r.falls('tape') < 1., still=max(r.speed('tape'), r.speed('plate')) < .03,
                released=np.linalg.norm(q-r.frame('hand')[1], axis=1).min() > .03, cup_stays=np.linalg.norm(r.frame('cup')[1]-r.frame('cup', 0)[1]) < .06,
                off_mm=1e3*np.linalg.norm((a-p)[:2]), tilt_deg=r.tilt('tape'))
