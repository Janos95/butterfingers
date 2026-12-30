"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-09/Mon_Oct__9_10%3A49%3A57_2023/recordings/MP4/20521388.mp4 | 0–1.02 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the red ketchup bottle into the red bowl. Recording: DROID RAIL+d027f2ae+2023-10-09-10h-49m-57s (a person teleoperates a Franka, CC-BY 4.0).

4.1 s: the jaws take the small bottle, which stands, across its body (34 mm); it is lifted 9 cm, carried 18 cm to the arm's right and let go over the bowl at 8.1 s, where it falls over against the rim.
Measured in the two room pictures (their cameras fitted anew to the arm's outline): the desk's corners and height, then every thing as a point on the desk or a circle at its rim, checked by drawing the model over both pictures (a few pixels off at most). The desk is taken as level; the fit says it may lean by up to 1.5 degrees.
The bottle is red all over, 34 mm wide and 110 mm high; the bowl 155 mm wide, 53 mm high. The green corn cob and the bread are loose and not touched.
Guesses: the weights, friction by material; the shelf at the side, clamps, chairs and the room are simplified."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0520                                                 # the desk's top

scene = dict(
    title='Put the red toy bottle into the red bowl', task='ketchup_in_red_bowl', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0343, full=True, points=.005))),
    objects=[
        dict(name='bottle', model=('sauce', dict(r=.0172, shoulder=.0800, height=.1100)), at=[.5265, -.0400, Z+.0002], **loose('plastic', .04)),
        dict(name='bowl', model='wide_red_bowl', at=[.5161, -.1861, Z+.0002], **loose('plastic', .12)),
        dict(name='corn', model='green_corn', at=[.5140, .0970, Z+.0002], yaw=172.5, **loose('plastic', .04)),
        dict(name='bread', model='toy_baguette', at=[.6350, -.0215, Z+.0002], yaw=2, **loose('plastic', .02)),
        dict(name='desk', model=('walnut_desk', dict(size=(.450, .627), shelf=(.445, .640, .1400))), at=[0.4386, -0.3123, Z], yaw=4.2),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('ketchup_in_red_bowl'),
)


def success(r):
    b, b0 = r.frame('bowl')[1], r.frame('bowl', 0)[1]
    p, start = r.points('bottle', 'bowl'), r.points('bottle', 'bowl', i=0)              # in the bowl's frame: floor 4 mm, rim 53 mm high, 78 mm from the middle
    foot = p[p[:, 2] < p[:, 2].min()+.004]
    return dict(in_bowl=np.linalg.norm(foot[:, :2], axis=1).max() < .072 and .001 < p[:, 2].min() < .030, was_outside=np.linalg.norm(start[:, :2], axis=1).min() > .080,
                bowl_stands=r.tilt('bowl') < 30 and np.linalg.norm(b-b0) < .06, put_down=r.falls('bottle') < 1.3, released=np.linalg.norm(r.points('bottle')-r.frame('hand')[1], axis=1).min() > .03,
                still=r.speed('bottle') < .03 and r.speed('bowl') < .03)
