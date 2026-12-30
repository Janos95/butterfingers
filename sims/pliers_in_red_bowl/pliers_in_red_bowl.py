"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-12-02/Sat_Dec__2_10%3A57%3A36_2023/recordings/MP4/23404442.mp4 | 0–5.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the pliers into the red bowl with the banana. Recording: DROID IRIS+89b42cd2+2023-12-02-10h-57m-36s (24.3 s; a person teleoperates a Franka, CC-BY 4.0).

Three red bowls, forks, a tube and a wooden shape sorter crowd a black desk. The jaws take the open pliers by the end of one handle (10.8 s, 14 mm), carry them 33 cm to the near bowl, turn them and let them
fall across the ball and the bowl's rim (18.0 s).
Measured by outlines and points in both room cameras, all fitted together with small corrections of the cameras (1 to 4 px): bowls (three alike), pliers (nine points), sorter, forks, tube, the desk's height and
front corner. Guesses: weights (pliers 130 g), the pliers' thickness and that they are one stiff piece, the ball's and banana's exact place, the green toy, the room behind, which is only roughly alike."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.2156
BOWL = (.5083, -.1037)

scene = dict(
    title='Put the pliers in the red bowl with the banana', task='pliers_in_red_bowl', exposure=.4, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))),
    objects=[
        dict(name='pliers', model='pliers', at=[.5881, .1234, TOP+.0002], **loose('metal', .13)),
        dict(name='bowl', model='shallow_red_bowl', at=[*BOWL, TOP+.0002], **loose('plastic', .06)),
        dict(name='ball', model='basketball', at=[.4915, -.1255, TOP+.0040], **loose('plastic', .02)),
        dict(name='banana', model=('toy_banana', dict(length=.086, r=.0125)), at=[.5100, -.0740, TOP+.0040], yaw=8., **loose('plastic', .03)),
        dict(name='room', model='toy_groceries_corner', at=[-.0006, .0018, -.0016]),
        dict(name='stand', model=('rail_stand', dict(edge=.235, y0=-.36, y1=.30, ground=-.945, clamps=())), at=[0, 0, 0]),
    ],
    views=views('pliers_in_red_bowl'),
)


def success(r):
    p, b = r.points('pliers', 'bowl'), r.frame('bowl')[1]        # in the bowl's frame: floor 3.4 mm, rim 45.5 mm high, 89 mm from the middle
    q = p.mean(0)
    return dict(in_the_bowl=np.hypot(*q[:2]) < .075 and np.mean(np.hypot(p[:, 0], p[:, 1]) < .089) > .55, off_the_table=r.points('pliers')[:, 2].min() > TOP+.0025, bowl_stands=r.tilt('bowl') < 30 and np.linalg.norm(b-r.frame('bowl', 0)[1]) < .06,
                banana_inside=np.linalg.norm(r.points('banana', 'bowl').mean(0)[:2]) < .08, put_down=r.falls('pliers') < 1.3, still=r.speed('pliers') < .04, let_go=np.linalg.norm(r.points('pliers')-r.frame('hand')[1], axis=1).min() > .02)
