"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_14%3A33%3A34_2023/recordings/MP4/20252535.mp4 | 0–2.8 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move a candle holder to the mirror at the back of a dresser.
Recording: DROID TRI+52ca9b6a+2023-10-23-14h-33m-34s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0), 12 s.
The jaws close on the stem from above, the hand carries the holder some 23 cm to the wall and opens there.
Measured: dresser, sill, mirror, lamp, box and holder (start and end place) by both outside cameras; the simulated arm lies on the arm of the video in all pictures looked at.
Not as in reality: the mirror is a dark pane that mirrors nothing; a sheet of paper and cables on the dresser are left out.
Guesses: mass of the holder, the room behind the arm, the drawers' insides (there are none), the far sides of box and lamp.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, MIRROR = .026, 22., .806                       # height of the dresser, its direction, and how far the mirror stands from the arm along it
_c, _s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """x to the wall, y along it to the left, z over the dresser."""
    return [round(float(_c*x-_s*y), 4), round(float(_s*x+_c*y), 4), round(TOP+z, 4)]


STEP = .066                                              # along the dresser: where its higher part with the wooden box begins


def dresser(title, name):
    return dict(
        title=title, task=name, exposure=.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.033, full=True, points=.005))),
        objects=[
            dict(name='holder', model='candle_holder', at=[.512, -.181, TOP+.0002], **loose('metal', .26)),
            dict(name='box', model='pale_crate', at=at(.548, .152, .2143), yaw=YAW),
            dict(name='room', model=('dresser_room', dict(ground=-.76)), at=[0, 0, TOP], yaw=YAW),
            dict(name='stand', model=('robot_stand', dict(ground=TOP-.76)), at=[0, 0, 0]),
        ],
        then=dict(seconds=.5, move=(0, 0, .02)), views=views(name),
        marks=dict(mirror=[at(MIRROR+.010, y, z) for y, z in ((-.28, .05), (-.28, .20), (.02, .20), (.02, .05))]),
        work=[[.512, -.181, TOP+.10], at(.634, -.245, .10), at(.440, -.080, .10)])          # where it stands and where it may go: the arm waits at the same place whatever the text


def ends(r):
    """The holder's place on the dresser, and what both tasks ask."""
    x, y = r.frame('holder')[1][:2] @ np.array([[_c, -_s], [_s, _c]])
    return x, y, dict(rests=settled(r, 'holder'), still=r.speed('holder') < .02, let_go=np.linalg.norm(r.points('holder')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('holder') < 1.3)


scene = dresser('Pick up the black candle holder and set it down at the back of the dresser, right before the mirror', 'candle_holder_to_mirror')


def success(r):
    x, y, rest = ends(r)
    return dict(before_mirror=MIRROR-x < .215, beside=-.30 < y < .04, **rest, to_mirror_mm=1e3*(MIRROR-x), along_mm=1e3*y)
