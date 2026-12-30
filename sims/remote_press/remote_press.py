"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_13%3A59%3A55_2023/recordings/MP4/20252535.mp4 | 0–2.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press the keys at one end of a black remote control. Recording: DROID TRI+52ca9b6a+2023-10-23-13h-59m-55s (10.2 s, a person teleoperates a Franka, CC-BY 4.0).

The hand comes down with closed jaws on the end of the remote where the coloured keys are, presses once and goes up again. The counter, the remote, the book, the spinner board and the
crayons were triangulated in both room cameras; the remote was then moved by 7 mm to fit the wrist picture at the press, where the two room cameras differ by 6 mm.
Guesses: the keys are one sprung plate (3 mm, 80 N/m); the real ones are single keys that nobody can tell apart in the pictures, so the text names the end of the remote only. The back of
the window room is plain. The wood block is fixed (too many loose things else).
Text actions: 10 of 10 from the usual starts, 1 of 10 from the wide ones: the recorded way does not follow a remote that lies elsewhere.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import NEW, loose

TOP, YAW = .2045, -22.2                                  # the counter: its height, how the wall behind it stands
REMOTE = (.7078, .0610)                                 # from the wrist picture at the press; the two room cameras differ by 6 mm here


def counter(book=((.616, .276), -40.6), remote=(REMOTE, 19.), spinner=((.4855, -.0209), 0.), spin=False, joints={}):
    """The room and what lies on the white counter."""
    z = TOP+.0002
    return [
        dict(name='remote', model='window_remote', at=[*remote[0], z], yaw=remote[1], joints={'keys': dict(mass=.012, friction=.02, damping=.4, mu=NEW['rubber'])}, **loose('plastic', .11)),
        dict(name='spinner', model=('spinner', dict(spin=True)) if spin else 'spinner', at=[*spinner[0], z+.0011], yaw=spinner[1], **({'joints': joints} if spin else {}), **loose('paper', .035)),
        dict(name='book', model='gorilla_book', at=[*book[0], z], yaw=book[1]),
        dict(name='carton', model='carton_box', at=[.560, -.350, z], yaw=-22.2-90+14),
        dict(name='crayons', model='crayon_box', at=[.600, -.375, z+.0584], yaw=40),
        dict(name='clamp', model='black_clamp', at=[.505, -.330, z+.0584], yaw=150),
        dict(name='room', model='window_room', at=[0, 0, TOP], yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ]


Z = TOP+.0002
scene = dict(
    title='Press the coloured keys at the end of the black remote control', task='remote_press', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        *counter(book=((.646, .267), -40.6)),
        dict(name='yellow_crayon', model='window_crayon', at=[.614, -.047, Z+.0011], yaw=163.7, **loose('plastic', .007)),
        dict(name='blue_crayon', model=('window_crayon', dict(rgb=(.10, .22, .32), n=2, name='blue')), at=[.671, -.095, Z+.0011], yaw=65, **loose('plastic', .013)),
        dict(name='wood_man', model='wood_man', at=[.392, -.186, Z], yaw=42, **loose('wood', .045)),
        dict(name='wood_block', model='window_wood_block', at=[.560, -.176, Z+.0011], yaw=10),
    ],
    views=views('remote_press'),
)


def success(r):
    q = 1e3*np.array([r.angle('remote/keys', i) for i in range(len(r.states))])
    moved = 1e3*np.linalg.norm(r.frame('remote')[1]-r.frame('remote', 0)[1])
    return dict(pressed=q.min() < -1.8, let_go=q[-1] > -.7, stays=moved < 40, others_stand=r.tilt('remote') < 30, deepest_mm=q.min(), moved_mm=moved)
