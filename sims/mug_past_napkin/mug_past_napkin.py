"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_10%3A41%3A18_2023/recordings/MP4/28451778.mp4 | 0–2.52 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift a white mug by its rim from behind a crumpled napkin and set it down between napkin and scoop. Recording: DROID TRI+52ca9b6a+2023-11-02-10h-41m-18s (10.7 s).

One finger goes into the mug at 3.4 s, the jaws hold the rim from 4.1 to 8.4 s, lift it 12 cm, carry it 17 cm, turn it by about 60 degrees and set it down at 8.5 s.
Measured: the rim in both room cameras by `round` (half of its edge points within 1 px) at the start and at the end: 100 mm high, 78 mm wide, both times the same height above the table. The table from five
points on it (a tile, two chips, a knife, its corner; the world is levelled by .016, -.022). The mug's handle from three pictures, about 8 degrees sure. In the sim the mug ends 8 mm from where it stands in the video.
Guessed: the wall's thickness (5 mm; the jaws read 9 mm, DROID reads up to 3.5 too much), weight, friction, what lies farther away on the table, the floor's height. The napkin is a rigid heap, kept low under the mug's handle."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

T, SPOT = -.0515, np.array([.4835, -.0416])          # the table's top; the middle of the free place

scene = dict(
    title='Move the white mug from behind the crumpled napkin to the spot between the blue scoop and the napkin', task='mug_past_napkin', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0055, full=True, points=.005))),
    objects=[
        dict(name='room', model='wooden_window_table', at=[.7121, .1677, T], yaw=64.2),
        dict(name='things', model='window_table_things', at=[0, 0, T]),
        dict(name='mug', model='wall_white_mug', at=[.5912, -.1714, T+.0002], yaw=66, **loose('glaze', .35)),
        dict(name='post_a', model='stanchion', at=[.5742, -.6713, -.7198]),
        dict(name='post_b', model='stanchion', at=[-.40, -.80, -.7198]),
        dict(name='stand', model=('robot_stand', dict(ground=-.72)), at=[0, 0, 0]),
    ],
    views=views('mug_past_napkin'),
)


def success(r):
    b, t = r.points('mug'), r.track('mug')
    return dict(in_spot=np.linalg.norm(t[-1][:2]-SPOT) < .05, on_table=-.003 < b[:, 2].min()-T < .004 and settled(r, 'mug'), put_down=r.falls('mug') < 1., still=r.speed('mug') < .02,
                hand_clear=np.linalg.norm(b-r.frame('hand')[1], axis=1).min() > .04, mug_off_mm=1e3*np.linalg.norm(t[-1][:2]-SPOT))
