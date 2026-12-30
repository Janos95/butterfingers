"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-06/Wed_Dec__6_17%3A27%3A28_2023/recordings/MP4/23804457.mp4 | 0–8.17 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the clear case from the second shelf to the top shelf of a black bookcase. Recording: DROID WEIRD+30c3da59+2023-12-06-17h-27m-28s (34 s, a person teleoperates a Franka, CC-BY 4.0).

A flat case of milky plastic leans in the upper right one of the stacked bins. 17.7 s: the jaws take it at its front end across its thickness (27 mm); 18.3 to 23 s: drawn out to the front; 24 to 28 s: led up past the edge of the top
shelf; 29.6 s: laid down flat there and let go, its front end over the edge. The hand goes back.
The Franka's path is ours, not the recorded one: along that its palm strikes the front edge of the bin. It
stands to the right of the recorded arm's place on a pedestal, turned to the shelves, holds the case across its thickness with the hand 83 degrees from upright, draws it out 20 cm along the fingers, lifts it outside and pushes
it in over the top shelf, 3 cm further in than the recorded hand. Before and after that it goes back 15 cm to turn the fingers, outside the shelves.
Measured in both room cameras (FINE, 0.71 and 0.68): the shelves' heights and front edge, their cheek, bins, the case's place, lean and size. Guesses: weight (110 g), what lies in the bins and on the shelves
(one fixed piece), what holds the case up in the bin (`beside`, an unseen cradle: in the video it leans on small things that hardly show). The case is drawn milky, not clear.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.03252, -.06119, .12503, -.08380, .97992, .18083, .00498], 374.3, 0.   # the wrist camera, fitted with both room cameras
YAW = 12.92                                              # of the bookcase
ORIGIN, TOP = np.array([.629, -.284, 0.]), .5605         # front edge of the shelves at the right cheek; the top shelf
_a = np.radians(YAW)
N, T = np.array([np.cos(_a), np.sin(_a), 0]), np.array([-np.sin(_a), np.cos(_a), 0])
# The clear case leans in the upper right bin: x along it, y across, z through it, as the jaws find it.
R = np.array([[.9800, .1983, .0156], [.1517, -.6942, -.7036], [-.1288, .6919, -.7104]])
CASE = [.7330, -.1170, .4025]
_q = [float(v) for v in mat_quat(np.linalg.qr(R)[0]*np.sign(np.diag(np.linalg.qr(R)[1])))]

scene = dict(
    back=.010, title='Move the flat grey case that leans in the upper right tray up to the shelf with the books', task='clear_case_up', exposure=1.5,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0260, full=True, points=.005))),
    objects=[
        dict(name='case', model='clear_case', at=CASE, quat=_q, **loose('plastic', .110)),
        dict(name='beside', model='case_cradle', at=CASE, quat=_q),
        dict(name='bookcase', model='bookcase', at=ORIGIN.tolist(), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.74)), at=[0, 0, 0]),
    ],
    views=views('clear_case_up'),
)


def success(r):
    p = (r.points('case')-ORIGIN) @ np.stack([N, T, [0, 0, 1]], 1)
    x, y, z = p.T
    return dict(on_top_shelf=TOP-.004 < z.min() < TOP+.030 and z.max() < TOP+.14 and x.mean() > .005 and 0 < y.min() and y.max() < .86, still=r.speed('case') < .03, put_down=r.falls('case') < 1.2,
                released=np.linalg.norm(r.points('case')-r.frame('hand')[1], axis=1).min() > .04, low_mm=1e3*(z.min()-TOP), high_mm=1e3*(z.max()-TOP), in_mm=1e3*x.mean(), y_mm=1e3*y.mean(), fall=r.falls('case'))
