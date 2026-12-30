"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-11/Wed_Oct_11_10%3A33%3A29_2023/recordings/MP4/20521388.mp4 | 0–1.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the orange bell pepper into the steel bowl. Recording: DROID RAIL+d027f2ae+2023-10-11-10h-33m-29s (a person teleoperates a Franka, CC-BY 4.0).

4.4 s: the jaws take the standing toy pepper (about 50 mm wide, recorded jaw width 46 mm: the real one gives); it is lifted 10 cm, carried 16 cm and let go in the bowl at 7.6 s, where it falls on its side.
Measured in the two room pictures (their cameras fitted anew to the arm's outline): the desk's corners and height, then every thing as a point on the desk or a circle at its rim, checked by drawing the model over both pictures (a few pixels off at most). The desk is taken as level; the fit says it may lean by up to 1.5 degrees.
The bowl is 116 mm wide and 44 mm high. The recording ends while the pepper still rocks, so the replay goes on for a second. Its place comes from the picture at the moment of the grip, 3 mm from that of the first picture.
Guesses: the weights, friction by material; the shelf at the side, clamps, chairs and the room are simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0475                                                 # the desk's top

scene = dict(
    title='Put the round red pepper on the left into the steel bowl', task='orange_pepper_in_steel_bowl', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0457, full=True, points=.005))),
    objects=[
        dict(name='pepper', model=('bell_pepper', dict(r=.0251, height=.0540, rgb=(.90, .17, .03))), at=[.6635, -.2085, Z+.0002], yaw=21.6, **loose('plastic', .03)),
        dict(name='bowl', model=('deep_steel_bowl', dict(height=.0440)), at=[.5250, -.0861, Z+.0002], **loose('metal', .15)),
        dict(name='block', model=('stacking_block', dict(size=(.0290, .0270, .0560), rgb=(.86, .84, .04))), at=[.5434, .1058, Z+.0002], yaw=-3, **loose('wood', .03)),
        dict(name='eggplant', model=('aubergine', dict(length=.092, width=.0290)), at=[.6855, .0410, Z+.0002], yaw=173.5, **loose('plastic', .03)),
        dict(name='strawberry', model=('toy_strawberry', dict(d=.042, h=.050)), at=[.6664, .2207, Z+.0002], yaw=15, **loose('plastic', .03)),
        dict(name='desk', model=('walnut_desk', dict(size=(.442, .626), shelf=(.437, .632, .1400))), at=[0.4255, -0.3225, Z], yaw=2.8),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),                  # the recording ends while the pepper still rocks
    views=views('orange_pepper_in_steel_bowl'),
)


def success(r):
    b, b0 = r.frame('bowl')[1], r.frame('bowl', 0)[1]
    p, start = r.points('pepper', 'bowl'), r.points('pepper', 'bowl', i=0)              # in the bowl's frame: floor 1.4 mm, rim 44 mm high, 58 mm from the middle
    return dict(in_bowl=np.linalg.norm(p[:, :2], axis=1).max() < .060 and 0 < p[:, 2].min() < .012, was_outside=np.linalg.norm(start[:, :2], axis=1).min() > .060,
                bowl_stands=r.tilt('bowl') < 30 and np.linalg.norm(b-b0) < .06, put_down=r.falls('pepper') < 1.3, released=np.linalg.norm(r.points('pepper')-r.frame('hand')[1], axis=1).min() > .03,
                still=r.speed('pepper') < .03 and r.speed('bowl') < .03)
