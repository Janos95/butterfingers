"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-14/Fri_Jul_14_17%3A26%3A16_2023/recordings/MP4/23404442.mp4 | 0–3.12 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Carry the orange fox mug past the other mugs and stand it beside the violet one. Recording: DROID IRIS+938130c4+2023-07-14-17h-26m-16s (12.5 s, CC-BY 4.0).

4.4 s the jaws pinch the wall of the fox mug at its rim (8 mm), drag it 2 cm as they close, carry it 43 cm over the tall white mug and let go at 10.4 s, 12 cm from the violet mug.
Seven mugs: rim circles in both room cameras (violet, white, blue one) or in one room camera and the hand camera (grey, fox, black, small one), 2 to 4 mm; table from the feet of the mugs, 4 mm.
The replay ends 4 mm from the real mug.
Guesses: the weights (260 to 420 g); the fox's ears at the rim are left out; the blue one and the small white one do not move; towel, kitchen paper, bin, bag and carton are of one piece with the room.
The rule: the fox mug stands less than 19 cm from the violet mug and 8 cm or more further from its start than the tall white mug, and neither of these two was pushed."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.0300
PLACES = dict(grey_mug=('grey', (.4680, -.1660), -160, .33), tall_mug=('tall', (.6247, .0595), 131, .42), violet_mug=('violet', (.5340, .1980), -68, .26), black_mug=('black', (.7205, .0785), -20, .38))
FOX = (.5722, -.1785)
fixed = dict(google_mug=('google', (.8060, -.0225), 150), small_mug=('small', (.6870, -.0140), -12))
scene = dict(
    title='Put the orange mug on the other side of the tall white mug, beside the mug with the violet pattern', task='fox_mug_across', exposure=.40,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0075, full=True, points=.005))),
    objects=[
        dict(name='room', model='mug_corner', at=[0, 0, TOP]),
        dict(name='fox_mug', model='fox_mug', at=[*FOX, TOP+.0002], yaw=75, **loose('glaze', .30)),
        *[dict(name=n, model=('row_mug', dict(kind=k)), at=[*p, TOP+.0002], yaw=w, **loose('glaze', m)) for n, (k, p, w, m) in PLACES.items()],
        *[dict(name=n, model=('row_mug', dict(kind=k)), at=[*p, TOP+.0002], yaw=w) for n, (k, p, w) in fixed.items()],
        dict(name='holder', model='roll_holder', at=[.6090, -.0785, TOP+.0002], yaw=-60),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('fox_mug_across'),
)


def success(r):
    m, v, w = (r.frame(n)[1] for n in ('fox_mug', 'violet_mug', 'tall_mug'))
    d = (m-v)[:2]
    way = np.linalg.norm(d)
    hand = np.linalg.norm(r.points('fox_mug')-r.frame('hand')[1], axis=1).min()
    return dict(beside=way < .19, past_the_white=m[1]-w[1] > .08, rests=settled(r, 'fox_mug') and abs(r.points('fox_mug')[:, 2].min()-TOP) < .004,
                others_stand=all(r.tilt(n) < 30 and np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in ('violet_mug', 'tall_mug')),
                put_down=r.falls('fox_mug') < 1.3, still=r.speed('fox_mug') < .03, hand_clear=hand > .02,
                way_mm=1e3*way, past_mm=1e3*(m[1]-w[1]), fall=r.falls('fox_mug'), hand_mm=1e3*hand)
