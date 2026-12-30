"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-12/Thu_Oct_12_10%3A46%3A34_2023/recordings/MP4/20521388.mp4 | 0–1.8 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the milk carton that lies on its side. Recording: DROID RAIL+daf8a660+2023-10-12-10h-46m-34s (a person teleoperates a Franka, CC-BY 4.0).

7.2 s: the jaws take the lying toy carton across its body (45 mm); it is lifted 5 cm, carried 16 cm along the desk and put down in front of the grey cylinder at 12.1 s, still on its side.
Measured in the two room pictures (their cameras fitted anew to the arm's outline): the desk's corners and height, then every thing as a point on the desk or a circle at its rim, checked by drawing the model over both pictures (a few pixels off at most). The desk is taken as level; the fit says it may lean by up to 1.5 degrees.
The carton is 44 x 45 x 109 mm. It stands 5 mm and 6 degrees from the place read in the first picture: the two cameras differ by that much here, and only from there on do the jaws take it without tipping it over, as in the recording. The recording ends with the open hand still around the carton; in the last second the hand goes up 6 cm, which is ours.
Guesses: the weights, friction by material; the shelf at the side, clamps, chairs and the room are simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0695                                                 # the desk's top

scene = dict(
    title='Put the milk carton at least 11 cm further to the right', task='milk_carton_left', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0446, full=True, points=.005))),
    objects=[
        dict(name='milk', model='milk_lying', at=[.7260, -.0970, Z+.0002], yaw=130, **loose('paper', .03)),
        dict(name='banana', model='toy_banana', at=[.6479, -.1301, Z-.0020], quat=[-.0615, .0313, -.3295, .9416], **loose('plastic', .03)),
        dict(name='pepper', model=('bell_pepper', dict(r=.0251, height=.0540, rgb=(.90, .17, .03))), at=[.7606, -.1729, Z+.0186], quat=[.6493, .1131, -.4326, .6152], **loose('plastic', .03)),
        dict(name='drum', model=('grey_drum', dict(r=.0205, height=.0610)), at=[.7300, .0590, Z+.0002], **loose('wood', .05)),
        dict(name='block', model=('stacking_block', dict(size=(.0560, .0280, .0290), rgb=(.86, .84, .04))), at=[.7490, .0920, Z+.0002], yaw=-15, **loose('wood', .03)),
        dict(name='desk', model=('walnut_desk', dict(size=(.450, .627), shelf=(.445, .640, .1400))), at=[0.4666, -0.324, Z], yaw=10.9),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, .060)),              # the recording ends with the open hand still around the carton
    views=views('milk_carton_left'),
)


def success(r):
    q, q0 = r.points('milk').mean(0), r.points('milk', i=0).mean(0)
    return dict(moved=q[1]-q0[1] > .105, on_the_desk=abs(r.points('milk')[:, 2].min()-Z) < .004 and .45 < q[0] < .85 and q[1] < .28, put_down=r.falls('milk') < 1.3, still=r.speed('milk') < .03,
                others_stand=max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('banana', 'pepper', 'drum', 'block')) < .06,
                released=np.linalg.norm(r.points('milk')-r.frame('hand')[1], axis=1).min() > .03)
