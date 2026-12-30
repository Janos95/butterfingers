"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2024-01-18/Thu_Jan_18_20%3A05%3A03_2024/recordings/MP4/23804457.mp4 | 0–5.49 s (59 fps video, 3.9× the robot’s speed) | Licence: CC BY 4.0

Take the orange tumbler off the right pile. Recording: DROID WEIRD+30c3da59+2024-01-18-20h-05m-03s, its first 21.6 of 41 s (a person teleoperates a Franka, CC-BY 4.0).

The jaws take the uppermost tumbler by its rim (13 s, 3 mm), pull it out and stand it on the bench (20 s). After it the recording takes the green and the navy one: left out, because
navy shows only a ring of 26 mm in the pile, 17 % of it, too little for `ready`.
Measured by circles on the rims in both room cameras: 89 mm wide, 153 mm high, 26 mm from rim to rim in the pile, 31 below the orange one, which was not pushed down as far. It ends 7 mm from where it stands in the video.
The three lower tumblers are one body: nobody takes them apart here, and four of them loose fill the engine's list of 128 contacts. In the video the wedged pile is dragged 40 mm at the first pull, here 15.
`ready` says HARD TO SEE: the orange one .47 (it stands in the pile). LOOK at "right pile": the other pile is on the left in the picture, looked at.
Left out: people, most of the lab. Guessed: 60 g a tumbler, the thickness of the walls. The path ends while the tumbler still settles, so the sim waits 1.2 s more.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from models.scenes.stacking_cups import BENCH, LAST, PILE_STEP, alone, lab_kitchen, tumbler

X, Y = .5311, .0551

scene = dict(
    title='Take the orange tumbler off the top of the right pile and stand it on the table', task='tumbler_orange_off', exposure=.40,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.003, full=True, points=.005))), then=dict(seconds=1.2, move=(0, 0, 0)),
    objects=[dict(name='three', model='three_tumblers', at=[X, Y, BENCH], **loose('plastic', .18)), tumbler('orange', X, Y, 2*PILE_STEP+LAST+.0003, step=.0045), *lab_kitchen()],
    views=views('tumbler_orange_off'),
)


def success(r):
    both, hand = ('three', 'orange'), r.frame('hand')[1]
    return dict(orange_stands_alone=alone(r, 'orange', ('three',)), pile_stands=alone(r, 'three', ('orange',)), released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in both) > .03,
                put_down=max(map(r.falls, both)) < 1., still=max(map(r.speed, both)) < .02)
