"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-16/Tue_Jan_16_15%3A49%3A05_2024/recordings/MP4/28451778.mp4 | 0–3.77 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the small white cup on the saucer. Recording: DROID TRI+52ca9b6a+2024-01-16-15h-49m-05s (16 s; a person teleoperates a Franka, CC-BY 4.0).

The hand takes the cup by its strap handle, the jaws at the strap's two sides (8.9 s, 10 mm), lifts it, turns it by 40 degrees and lets it go in the saucer's hollow (13.6 s). The whole path is replayed.
Measured: cup, saucer and bowl by their rims in both room cameras, the handle by the wrist picture and by where the jaws hold it, counter, wall and the rest by their feet; cameras and recorded hand agree
within 3 mm at the grip.
Guesses: weights (cup 120 g, saucer 160 g), the hollow of the saucer (45 mm wide, 5.6 mm above the table). The room is colander_tile_counter. Not there: the beans in the bowl, the white lids beside the paper
cup, the yellow tissue under the napkin, bottles at the sink; the print of the paper cups is another."""
import numpy as np

from models.scenes.robot_views import TRI, arm, views
from engine.materials import loose
from engine.success import settled

TOP = .0750                                                     # the counter
CUP, SAUCER = (.5090, -.1855), np.array([.5075, .0340])

scene = dict(
    title='Put the small white cup on the empty saucer', task='cup_on_saucer', exposure=0.,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.010, full=True, points=.005))),
    objects=[
        dict(name='cup', model='teacup', at=[*CUP, TOP+.0002], yaw=99.3, **loose('glaze', .12)),
        dict(name='saucer', model='white_saucer', at=[*map(float, SAUCER), TOP+.0009], **loose('glaze', .16)),
        dict(name='bowl', model=('candy_white_bowl', dict(r_bot=.042, r_top=.079, h=.055)), at=[.6120, -.2410, TOP+.0002], **loose('glaze', .30)),
        dict(name='dish', model=('dish_with_sachet', dict(r=.0440)), at=[.6370, -.0700, TOP+.0002], yaw=110., **loose('glaze', .08)),
        dict(name='near_cup', model=('paper_cup', dict(r=.0440, foot=.0300, height=.118)), at=[.6600, -.3890, TOP+.0002], **loose('paper', .012)),
        dict(name='far_cup', model=('paper_cup', dict(r=.0440, foot=.0300, height=.118)), at=[.5590, .2430, TOP+.0002], **loose('paper', .012)),
        dict(name='napkin', model=('block', dict(size=(.270, .170, .0006), r=.0001, rgb=(.90, .90, .89), rough=.8)), at=[.5130, .0640, TOP+.0001], yaw=113.),
        dict(name='counter', model='colander_tile_counter', at=[.2518, .1003, TOP], yaw=21.7),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.905, 4))), at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('cup_on_saucer'),
)


def success(r):
    c = r.points('cup', 'saucer')                               # in the saucer's frame: the hollow is 45 mm wide, 5.6 mm above the table; the cup's foot is 39 mm wide
    foot = c[c[:, 2] < c[:, 2].min()+.002]
    return dict(on_saucer=np.linalg.norm(foot[:, :2].mean(0)) < .012 and .003 < c[:, 2].min() < .0085, stands=settled(r, 'cup') and r.tilt('saucer') < 4, saucer_stays=np.linalg.norm(r.frame('saucer')[1]-r.frame('saucer', 0)[1]) < .06,
                put_down=r.falls('cup') < 1., hand_away=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .04, still=r.speed('cup', last=.4) < .03)
