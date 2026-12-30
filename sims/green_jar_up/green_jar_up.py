"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-11/Tue_Jul_11_23%3A12%3A17_2023/recordings/MP4/23404442.mp4 | 0–3.83 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the clear jar with the green lid up. Recording: DROID IRIS+226b9f35+2023-07-11-23h-12m-17s (16.3 s; a person teleoperates a Franka, CC-BY 4.0).

The Franka's path is ours. Along the recorded hand's path it stood the jar up as well, but only from 6 of 10 usual and 4 of 10 wide starts: its thicker fingers let go of the jar while it still leaned.
Ours takes the jar steeper from above and lets go 12 mm over the table: 10 of 10 and 9 of 10.
The recorded hand takes the lying jar across, turns it up over 6 s and lets go at 15.6 s. Measured: both room cameras (both FINE); jar by the edges of its foot, shoulder and lid, bottle and bowl by circles, table by its edge.
The jar is a square one with round edges, 73 mm wide: the open jaws (85 mm) leave 6 mm on each side.
Guesses: the weights (jar 80 g, empty; bottle 300 g), the friction, the jar's hidden foot. Weak: 23 of 32 with the jar 5 mm and 4 degrees off, and with friction x0.7 or x1.5 the recorded hand does it in 1 of 8 only."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

BASE, AXIS = (.6735, .3320), np.radians(-90.5)                # middle of its foot, and where its lid points
D = np.array([np.cos(AXIS), np.sin(AXIS), 0])
LIES = mat_quat(np.stack([[0, 0, -1.], np.cross(D, [0, 0, -1.]), D], 1)).tolist()   # on one of its flat sides, the gap between the labels up

scene = dict(
    title='Stand the clear jar with the green lid up', task='green_jar_up', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.073, full=True, points=.005))),
    objects=[
        dict(name='room', model=('flag_nook', dict(later=True)), at=[.023, .010, 0], yaw=4),
        dict(name='jar', model=('cutlery_clear_jar', dict(lid=True)), at=[*BASE, .0368], quat=LIES, **loose('plastic', .080)),
        dict(name='bottle', model='clear_green_bottle', at=[.6830, .5110, .0002], yaw=48, **loose('plastic', .30)),
        dict(name='bowl', model='glass_bowl', at=[.7400, .0240, .0092], yaw=60),
        dict(name='orange_lid', model='orange_lid', at=[.7430, .0230, .0002]),
        dict(name='cooker', model='white_cooker', at=[1.0200, .1470, .0002], yaw=-99),
        dict(name='steamer', model='steamer', at=[.9730, .4600, .0002], yaw=-105),
        dict(name='holder', model='roll_holder', at=[.8260, .5640, .0002], yaw=-60),
        dict(name='stand', model=('black_low_stand', dict(ground=-.750)), at=[0, 0, 0]),
    ],
    views=views('green_jar_up'),
)


def success(r):
    jar = r.frame('jar')[1]
    return dict(upright=r.tilt('jar') < 4, stands=abs(jar[2]) < .004, lay=r.tilt('jar', 0) > 80, on_table=.46 < jar[0] < 1.2 and -.1 < jar[1] < .75,
                released=np.linalg.norm(r.points('jar')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('jar') < 1., still=r.speed('jar') < .03)
