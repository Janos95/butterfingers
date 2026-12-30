"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-22/Mon_Jan_22_10%3A54%3A24_2024/recordings/MP4/20252535.mp4 | about 2.65–5.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lay the smaller remote on the white book with the buttons facing up. Recording: DROID TRI+52ca9b6a+2024-01-22-10h-54m-24s (CC-BY 4.0), from 11.2 s to the end.

What happens: the hand closes on the remote control in the middle of the small table at 4 s, carries it to the book and opens at 9.7 s, so that
it lies on the book. In the first 11 s of the recording the hand turns the book over. That part is cut off: the real book is limp and bends, a
stiff one lands about 7 cm from the recorded place and is squeezed between hand and table (overlap 2.2 mm).

Measured: the corners of the table top, the book after its turn and both remote controls from points seen in both outside cameras (rays meet within
1 to 7 mm); the width of the remote control from the closed gripper (45.7 mm), its thickness (21.5 mm) from the height of its top.

Guessed: the masses (book 165 g, remote control 100 g, television remote control 130 g). The room is built after the pictures and
Weak: the book is one stiff block, the real one bends; its cover has no readable print.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, MID, YAW = -.0930, (.5235, .0185), 1.5

FACE_UP = [np.cos(np.radians(-4.3)/2), np.sin(np.radians(-4.3)/2), 0, 0]            # x y z w: turned over about its long side, then by -4.3 degrees


scene = dict(
    title='Lay the smaller remote on the white book with the buttons facing up', task='remote_on_book', exposure=.6,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0457, full=True, points=.005))), then=dict(seconds=.5, move=(0, 0, 0)),
    objects=[
        dict(name='book', model='white_paperback', at=[.5680, -.0670, TOP+.0052], quat=FACE_UP, **loose('paper', .165)),
        dict(name='remote', model=('dark_remote', dict(size=(.172, .0452, .0215))), at=[.4623, .1245, TOP+.0002], yaw=18.5, **loose('plastic', .100)),
        dict(name='tv', model=('dark_remote', dict(size=(.226, .050, .021), keys='tv')), at=[.4880, .2035, TOP+.0002], yaw=-3.6, **loose('plastic', .130)),
        dict(name='table', model='small_side_table', at=[*MID, TOP], yaw=YAW),
        dict(name='room', model='sofa_corner', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.5998)), at=[0, 0, 0]),
    ],
    views=views('remote_on_book'),
)


def success(r):
    b, k, hand = r.points('book'), r.points('remote', of='book'), r.frame('hand')[1]
    m = k.mean(0)                                                                   # the book lies face up: its own z points down
    return dict(remote_on_book=-.030 < k[:, 2].min() and k[:, 2].max() < -.0035 and abs(m[0]) < .07 and abs(m[1]) < .05, remote_flat=r.tilt('remote') < 5, remote_put_down=r.falls('remote') < 1.,
                still=max(r.speed(n) for n in ('book', 'remote')) < .02, released=np.linalg.norm(r.points('remote')-hand, axis=1).min() > .03,
                book_stays=np.linalg.norm(r.track('book')[-1]-r.track('book')[0]) < .06 and abs(b[:, 2].min()-TOP) < .06, tv_stays=np.linalg.norm(r.track('tv')[-1]-r.track('tv')[0]) < .06,
                remote_falls=r.falls('remote'), off_x_mm=1e3*m[0], off_y_mm=1e3*m[1])
