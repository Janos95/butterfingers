"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_15%3A20%3A10_2023/recordings/MP4/28451778.mp4 | 0–4.03 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the clear bottle from behind the blue game frame and put it at the end of the table. Recording: DROID TRI+52ca9b6a+2023-11-02-15h-20m-10s (17 s, a person teleoperates a Franka, CC-BY 4.0).

The hand comes down between the frame and the wall, takes the bottle by its cap (9.4 s, 28 mm), lifts it out over the frame's side (10 to 12 s) and stands it at the table's end behind the mug (14 s).
Desk, book and mug are those of remote_before_frame, five minutes earlier; the frame was turned 7 degrees and moved 3 cm since then (measured by its upper corners and feet, 5 mm), but stands 2 cm further along here, as a letter tile fixed to that desk lies under its real foot; the remote lies where that sim's path ends.
Measured in both room cameras: the bottle's top and foot at the end (4 mm); at the start it stands where the jaws shut. The clear bottle is drawn milky, as clear things are new; at 256 pixels the real one could hardly be seen.
Guesses: 30 g for the empty bottle, its grooves. Router, spoon, game pieces and tiles do not move.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.1355                                             # desk, book, frame and mug are those of remote_before_frame, five minutes earlier
BOTTLE, REMOTE, BOOK, FRAME, FRAME_YAW, MUG = (.7120, .0530), (.5290, .1780), (.5700, -.1785), (.6312, .0915), 79.2, (.5550, .3240)

scene = dict(
    title='Take the clear bottle that stands between the wall and the blue game frame and put it on the empty end of the table, past the white mug', task='bottle_behind_frame', exposure=.45,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0284, full=True, points=.005))),
    objects=[
        dict(name='desk', model='house_desk', at=[.2805, -.329, TOP], yaw=77.3),
        dict(name='bottle', model='remote_water_bottle', at=[*BOTTLE, TOP+.0002], **loose('plastic', .03)),
        dict(name='remote', model='tv_remote', at=[*REMOTE, TOP+.0002], yaw=246, **loose('plastic', .13)),
        dict(name='book', model='dark_paperback', at=[*BOOK, TOP+.0002], yaw=21, **loose('paper', .24)),
        dict(name='frame', model='four_frame', at=[*FRAME, TOP+.0002], yaw=FRAME_YAW, **loose('plastic', .35)),
        dict(name='mug', model='frog_white_mug', at=[*MUG, TOP+.0002], yaw=-122, **loose('glaze', .33)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('bottle_behind_frame'),
)


def success(r):
    p, c = r.points('bottle'), r.frame('bottle')[1]
    others = 'remote', 'book', 'frame', 'mug'
    return dict(at_the_end=c[1] > .36, on_table=abs(p[:, 2].min()-TOP) < .004, rests=settled(r, 'bottle'), others_stand=all(r.tilt(n) < 30 and np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in others),
                put_down=r.falls('bottle') < 1.3, still=r.speed('bottle') < .03, hand_clear=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .05, x_mm=1e3*c[0], y_mm=1e3*c[1])
