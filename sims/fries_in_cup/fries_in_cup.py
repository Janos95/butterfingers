"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-10/Mon_Jul_10_21%3A52%3A44_2023/recordings/MP4/25455306.mp4 | 0–5.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put two toy fries from a plate into a cup, one after the other. Recording: DROID PennPAL+acda9df3+2023-07-10-21h-52m-44s (a person teleoperates a Franka, CC-BY 4.0).

Two steps: the hand starts 24 cm away, takes the near chip out of the plate, drops it into the cup, comes back for the far one and drops that too. Both fall about 7 cm, as in the video.
Measured with both room cameras: the two chips, plate, cup, tray, burger, grey plate and the crowd behind them; the chips' width from the jaws (11 mm). The room is the one of the other PennPAL toy-kitchen sims.
Guesses: all weights; the cup's inside (a third chip leans in it and is one piece with it); the plate's floor is 5 mm thick, so that the pads reach under the chips' middle.
Weak: from outside the chips can hardly be seen once they are in the cup.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0655                                              # the table's top
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0112, full=True, points=.005)))

scene = dict(
    title='Put the two toy fries from the plate into the green cup', task='fries_in_cup', exposure=.32, arm=HAND,
    objects=[
        dict(name='near_fry', model='fry', at=[.5026, -.1585, Z+.0056], yaw=94.2, **loose('plastic', .006)),
        dict(name='far_fry', model='fry', at=[.5369, -.2115, Z+.0053], yaw=145.1, **loose('plastic', .006)),
        dict(name='plate', model='sand_plate', at=[.5930, -.1502, Z+.0001], **loose('plastic', .18)),
        dict(name='cup', model='fry_cup', at=[.3810, -.1070, Z+.0045], yaw=200, **loose('plastic', .045)),
        dict(name='tray', model=('breakfast_black_tray', dict(length=.232, width=.150, height=.026)), at=[.3830, -.0430, Z+.0002], yaw=88),
        dict(name='burger', model='toy_burger', at=[.572, .153, Z+.0002]),
        dict(name='slate', model=('grey_plate', dict(r=.130)), at=[.762, .157, Z+.0002]),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.642, .295, Z], yaw=96.4),
        dict(name='basket', model='red_basket', at=[.700, -.640, Z+.0002], yaw=80),
        dict(name='things', model='toy_table_things', at=[0, 0, Z]),
        dict(name='table', model=('breakfast_table', dict(depth=.96, y0=-.855, y1=.85, ground=-.70)), at=[.262, .06, Z]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('fries_in_cup'),
)


def success(r):
    def inside(n):                                       # its middle below the rim and between the walls
        p = r.points(n, 'cup').mean(0)
        return np.hypot(*p[:2]) < .034 and 0 < p[2] < .066
    hand = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('near_fry', 'far_fry'))
    # let go above the cup, as in the video
    return dict(near_in_cup=inside('near_fry'), far_in_cup=inside('far_fry'), not_thrown=max(r.falls('near_fry'), r.falls('far_fry')) < 1.3, cup_stands=r.tilt('cup') < 30, still=max(r.speed('near_fry'), r.speed('far_fry')) < .05,
                let_go=hand > .02)
