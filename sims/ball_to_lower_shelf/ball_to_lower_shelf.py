"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-25/Wed_Oct_25_17%3A12%3A00_2023/recordings/MP4/20252535.mp4 | 0–3.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the tennis ball from the top shelf of a wire shoe rack and lay it on the lower shelf.
Recording: DROID TRI+52ca9b6a+2023-10-25-17h-12m-00s (14 s, a person teleoperates a Franka, CC-BY 4.0).

5.6 s: the jaws close round the ball (59 to 62 mm), which lies between a blue hanger and a straw hat; 7 to 10 s: it is led round the front of the top shelf; 10.8 s: it is let go on the lower one.
It stays lying between two wires.
The Franka's path is ours, not the recorded one: along that its palm strikes the rack on the way in between the shelves.
It
leans the hand 20 degrees and lets go 1 cm above the shelf.
Measured in both room cameras by the builder of the first round: rack (foot of its first post, direction, slope of the table), its wires, ball, hanger, sneakers, cap and hat.
Both cameras FINE (0.67 and 0.74).
The ball lies where it comes to rest on the wires, 5 mm from its measured place.
Guesses: weights (ball 58 g, as tennis balls are; hanger 40 g), the room behind the table.
The ball is one firm body, the real one gives by a few mm.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

FOOT, YAW, ACROSS, ALONG = (.6104, -.5897, -.0673), 3.21, .0132, -.0173      # the rack: foot of its first post, direction, slope of the table


def _turn(yaw=0., nose=0.):
    a = np.radians(YAW)
    x, y = np.array([np.cos(a), np.sin(a), ACROSS]), np.array([-np.sin(a), np.cos(a), ALONG])
    x /= np.linalg.norm(x)
    y -= x*(x @ y)
    y /= np.linalg.norm(y)
    b = np.radians(yaw)
    m, c, s = np.stack([np.cos(b)*x+np.sin(b)*y, np.cos(b)*y-np.sin(b)*x, np.cross(x, y)], 1), np.cos(np.radians(nose)), np.sin(np.radians(nose))
    return m @ [[c, 0, s], [0, 1, 0], [-s, 0, c]]


R = _turn()


def on(u, v, h=0.):
    """A place given in the rack's frame."""
    return [round(float(q), 4) for q in np.array(FOOT)+R @ (u, v, h)]


def quat(yaw=0., nose=0.):
    m = _turn(yaw, nose)
    w = np.sqrt(1+np.trace(m))/2
    return [round(float(q), 5) for q in ((m[2, 1]-m[1, 2])/4/w, (m[0, 2]-m[2, 0])/4/w, (m[1, 0]-m[0, 1])/4/w, w)]


navy = lambda side: ('sneaker', dict(side=side, pair='navy'))
scene = dict(
    title='Take the tennis ball from the top shelf of the shoe rack and put it on the lower shelf', task='ball_to_lower_shelf', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.065, full=True))),
    objects=[
        dict(name='rack', model='black_shoe_rack', at=on(0, 0), quat=quat()),
        dict(name='ball', model=('green_tennis_ball', dict(r=.0325)), at=[0.61426, -0.3351, 0.27879], quat=[-0.09334, 0.02467, 0.5297, 0.84267], **loose('cloth', .058)),
        dict(name='hanger', model='tube_hanger', at=on(.041, .1765, .3286), quat=quat(-3.3, 1.0), **loose('plastic', .040)),
        dict(name='shoe', model=navy(-1), at=on(.255, .380, .3222), quat=quat(164.6)),
        dict(name='shoe_far', model=navy(1), at=on(.181, .176, .3338), quat=quat(209, 1.0)),
        dict(name='cap', model='rack_things', at=on(0, 0), quat=quat()),
        dict(name='hat', model='straw_hat', at=on(.115, .565, .1447), quat=quat()),
        dict(name='table', model=('shoe_dining_table', dict(u=(-.205, 1.21), v=(-.13, .905), edge=.425, ground=-.68)), at=on(0, 0, -.0004), quat=quat()),
        dict(name='things', model='hat_table_accessories', at=on(0, 0), quat=quat()),
        dict(name='room', model='shoe_dining_room', at=[0, 0, 0]),
        dict(name='chair', model='dining_chair', at=[.52, -1.25, -.7598], yaw=170),
        dict(name='chair_far', model='dining_chair', at=[.15, 1.95, -.7598], yaw=10),
        dict(name='stand', model=('robot_stand', dict(ground=-.760)), at=[0, 0, 0]),
    ],
    views=views('ball_to_lower_shelf'),
)


def success(r):
    p = (r.track('ball')[-1]-FOOT) @ R                     # in the rack's frame
    hand = np.linalg.norm(r.track('ball')[-1]-r.frame('hand')[1])
    return dict(on_the_lower_shelf=bool(.165 < p[2] < .185 and 0 < p[0] < .291 and 0 < p[1] < .80), lies_still=r.speed('ball') < .03, put_down=r.falls('ball') < 1.2, let_go=hand > .08,
                height_mm=1e3*p[2], across_mm=1e3*p[0], along_mm=1e3*p[1], speed=r.speed('ball'), hand_mm=1e3*hand)
