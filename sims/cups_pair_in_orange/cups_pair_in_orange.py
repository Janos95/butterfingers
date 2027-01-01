"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-07-07/Fri_Jul__7_16%3A20%3A33_2023/recordings/MP4/22008760.mp4 | 2.48–4.12 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift the blue cup and the yellow cup that stands in it together and put both into the orange cup. Recording: DROID AUTOLab+5d05c5aa+2023-07-07-16h-20m-33s from 9.9 s to its end at 18 s (a person teleoperates a Franka, CC-BY 4.0).

One finger goes into the yellow cup, the other stays outside the blue one; the jaws take both walls at once (11.4 s, 7 mm), lift the pair and let it go in the orange cup.
Before that the recording puts the yellow cup into the blue one. That part is left out: in the video it pushed the blue cup 10 mm aside, here (1 mm of play instead of wedged walls) it
did not, and the second grip came down on the rim. The pair starts where circles on its rim in both room cameras put it at 9.6 and 9.9 s (y between -.104 and -.107 in four fits; -.107 is taken, where the finger that goes into the yellow cup rubs least on its wall; the height, left free, came out right).
Bench, cups and sizes as in blue_cup_in_yellow, five minutes earlier; the bench is 44 mm higher here (its holes lie at the same x, y).
The two are one body here. As two bodies the replay passes as well (32 of 32 with both hands, Franka overlap .51 mm: the jaws do hold both walls), but the usual starts of engine/batch.py move nested things one by one and push them into each other.
So a grip on the yellow rim alone lifts both, as with walls that wedge.
A cup stands with its foot on a ledge in the next one; few sides and points, because the engine takes 128 contacts. Guessed: 45 g a cup, the thickness of the walls, 18 g a block.
Left out: a red block at the far side, a yellow wedge of wood, strips of tape; the people at the desks.
"""
import numpy as np

from models.scenes.robot_views import AUTOLAB, arm, views
from engine.materials import loose
from models.scenes.stacking_cups import CUP, ORANGE, block, cup, nested, room

TABLE = -.0021

scene = dict(
    title='Pick up the blue cup together with the yellow cup inside it and put both into the orange cup', task='cups_pair_in_orange', exposure=.45,
    arm=dict(arm(wrist=AUTOLAB), hand=('robotiq_hand', dict(grip=.004, full=True, points=.005))),
    objects=[
        dict(name='pair', model='cup_pair', at=[.5900, -.1070, TABLE], **loose('plastic', 2*CUP)), cup('orange', ORANGE, .5201, -.1963, TABLE),
        block('blue_block', ('stacking_block', dict(size=(.028, .036, .029))), .4474, -.1190, TABLE, -2.7), block('green_block', 'octagon', .5115, .1095, TABLE),
        *room(TABLE)],
    views=views('cups_pair_in_orange'),
)


def success(r):
    c, hand = ('pair', 'orange'), r.frame('hand')[1]
    o = r.track('orange')
    return dict(pair_in_orange=nested(r, 'pair', 'orange'), upright=max(map(r.tilt, c)) < 5, on_table=abs(r.frame('orange')[1][2]-TABLE) < .003,
                orange_stays=np.linalg.norm(o[-1]-o[0]) < .06, released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in c) > .04,
                put_down=max(map(r.falls, c)) < 1.3, still=max(map(r.speed, c)) < .02, step_mm=1e3*(r.frame('pair')[1]-r.frame('orange')[1])[2])
