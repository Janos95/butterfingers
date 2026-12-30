"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-11-18/Sat_Nov_18_17%3A54%3A40_2023/recordings/MP4/22008760.mp4 | 0–4.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put a white paper cup, upside down, over the one next to it. Recording: DROID AUTOLab+cf2a60c6+2023-11-18-17h-54m-40s, its first 17 of 28 s (a person teleoperates a Franka, CC-BY 4.0).

The jaws take the cup ("right": seen from the arm; for the outside camera it is the front one) round its foot (7.7 s), lift it 16 cm, lower it over the middle cup and let go (14.1 s). A third pair of cups stands beside.
Measured: the cups by circles on both edges in both room cameras (90 mm wide, 107 mm high; the next one stands 9 mm higher, seen on the pair), the bench by its holes.
The recorded jaws close to 57 mm, here they stop at 63 mm, near the finger tips: the cup is stiff here, and the real fingers may also fold a little round it (a guess, the video does not show which).
The held cup has rows of points 5 mm apart up its side (`rings`): without them the jaws of the recorded hand sank 6.6 mm through its .8 mm wall and the engine did not see it.
Left out: the rest of the recording, where both cups go over the pair. That grip holds the inner cup only by squeezing the outer one, which stiff cups cannot show. Guessed: 11 g a cup, walls .8 mm, the boxes behind the bench.
DOUBTFUL (ready --physics): start 26/32 with the cup off by 5 mm; width 7.7-14.1 s: jaws 63.3 mm apart, recorded 57.1. The Franka reaches the limit of 1.00 mm of overlap for .01 s while it closes.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from models.scenes.stacking_cups import LENS

TABLE, STEP = .0910, .0091

scene = dict(
    title='Pick up the front paper cup and put it over the paper cup in the middle, upside down as they stand', task='paper_cup_over_cup', exposure=.40,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.056, full=True, points=.005))), then=dict(seconds=1.5, move=(0, 0, .06)),
    objects=[
        dict(name='right', model=('stacking_paper_cup', dict(n=40, rings=7)), at=[.5325, -.0287, TABLE], **loose('paper', .011)),
        dict(name='middle', model='stacking_paper_cup', at=[.5198, .0780, TABLE], **loose('paper', .011)),
        dict(name='left_pair', model=('stacking_paper_cup', dict(count=2)), at=[.5030, .2205, TABLE], **loose('paper', .022)),
        dict(name='bench', model=('ring_sorting_bench', dict(ground=-.791)), at=[.3205, -.648, TABLE], yaw=6.8),
        dict(name='pole', model='pole', at=[.8030, .0150, TABLE], yaw=6.8),
        dict(name='pencil', model='yellow_pencil', at=[.6866, -.3628, TABLE+.0002], yaw=29),
        dict(name='stand', model='ring_sorting_stand', at=[0, 0, 0]),
        dict(name='room', model=('ring_sorting_room', dict(fringe=((1.60, -.90), (.28, -.80)), stool=None, chairs=((1.95, .45, 20), (1.9, 1.3, 60), (1.95, -1.1, 15)))), at=[0, 0, 0]),
        dict(name='carton', model=('stacking_block', dict(size=(.34, .40, .30), rgb=(.36, .22, .12))), at=[1.52, -.42, .0554]),
        dict(name='carton_floor', model=('stacking_block', dict(size=(.36, .34, .34), rgb=(.38, .24, .13))), at=[1.18, .40, -.6998], yaw=10),
    ],
    views=views('paper_cup_over_cup'),
)


def success(r):
    a, b, c, hand = r.frame('right')[1], r.frame('middle')[1], ('right', 'middle', 'left_pair'), r.frame('hand')[1]
    d = a-b
    return dict(over_middle=bool(np.hypot(*d[:2]) < .006 and abs(d[2]-STEP) < .004), upright=max(map(r.tilt, c)) < 5, on_table=abs(b[2]-TABLE) < .003,
                others_stay=max(np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) for n in ('middle', 'left_pair')) < .06, released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in c) > .02,
                put_down=max(map(r.falls, c)) < 1.5, still=max(map(r.speed, c)) < .02, step_mm=1e3*d[2], off_mm=1e3*np.hypot(*d[:2]))
