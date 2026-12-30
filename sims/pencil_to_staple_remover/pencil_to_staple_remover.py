"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-12-02/Sat_Dec__2_17%3A26%3A42_2023/recordings/MP4/20521388.mp4 | 0–1.95 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lay a yellow pencil down next to the staple remover. Recording: DROID RAIL+d027f2ae+2023-12-02-17h-26m-42s (a person teleoperates a Franka, CC-BY 4.0).

The hand starts 64 cm away, high up at the side. 4.7 s: the jaws close across the pencil's middle, 5 to 6 s: they lift it by 10 cm and carry it back over the table, 7.5 s: it lies 23 cm from where it was
and 12 cm from the staple remover, the jaws open; the recording ends .5 s later with the hand 2 cm above it, so the hand waits there for one more second.
Measured with both room cameras: the pencil (length and place at start and end), the three markers, the staple remover. Table, room and markers come from the sims of the same afternoon.
Guesses: all weights, the pencil's thickness (7.8 mm). The recorded jaws press on the table while they grip (about 60 N on the arm). The staple remover has a dark cap in the video, here it is all black.
The recorded path and the Franka's end within 5 mm of where the pencil lies in the video.
"""
from math import cos, radians, sin

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

X, Y, Z = .8501, .0334, -.0742                          # the table's middle, from eraser_round_table, filmed 5 minutes before
START, GOAL = np.array([.6525, .1425]), np.array([.5473, -.0566])
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0078, full=True, points=.005)))


def lying(yaw):
    """x y z w: a thing that stands along z laid down, its top towards yaw (degrees)."""
    a, s = radians(yaw)/2, .5**.5
    return [-s*sin(a), s*cos(a), s*sin(a), s*cos(a)]


scene = dict(
    title='Move the yellow pencil next to the staple remover', task='pencil_to_staple_remover', exposure=.55, arm=HAND, then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='pencil', model='yellow_hex_pencil', at=[*START, Z+.0001], yaw=139.9, **loose('wood', .006)),
        dict(name='blue', model=('rail_marker', dict(ink='blue')), at=[.7684, -.1354, Z+.0001], yaw=230, **loose('plastic', .018)),
        dict(name='lying', model=('rail_marker', dict(ink='blue')), at=[.7155, .3379, Z+.0089], quat=lying(-40.1), **loose('plastic', .018)),
        dict(name='orange', model=('rail_marker', dict(ink='orange')), at=[.7421, -.3313, Z+.0001], yaw=230, **loose('plastic', .018)),
        dict(name='puller', model='staple_puller', at=[.5566, -.1791, Z+.0001], yaw=272, **loose('plastic', .03)),
        dict(name='table', model='round_oak', at=[X, Y, Z], yaw=60),
        dict(name='stand', model=('rail_stand', dict(ground=-.810)), at=[0, 0, 0]),
        dict(name='room', model='grey_small_meeting_room', at=[0, 0, 0]),
    ],
    views=views('pencil_to_staple_remover'),
)


def success(r):
    q = r.frame('pencil')[1]
    ends = r.points('pencil')[:, 2]
    return dict(next_to_remover=np.hypot(*(q-r.frame('puller')[1])[:2]) < .17, on_the_table=abs(q[2]-Z) < .004 and np.hypot(q[0]-X, q[1]-Y) < .43, flat=ends.max()-Z < .012, put_down=r.falls('pencil') < 1., still=r.speed('pencil') < .05,
                others_untouched=max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('blue', 'lying', 'orange', 'puller')) < .06,
                let_go=np.linalg.norm(r.points('pencil')-r.frame('hand')[1], axis=1).min() > .02, goal_mm=1e3*np.hypot(*(q[:2]-GOAL)))
