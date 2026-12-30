"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-06-12/Mon_Jun_12_16%3A32%3A39_2023/recordings/MP4/20521388.mp4 | 0–3.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue toy cup out of the orange one and stand it in the sink of the toy kitchen. Recording: DROID RAIL+d027f2ae+2023-06-12-16h-32m-39s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

One finger goes into the blue cup, the other stands between it and the sink; while they close (8.4 s) both cups slide 2 cm over the counter. The cup hangs on 5 mm of its rim, comes out of the orange mug
(9.5 s), goes 15 cm over to the sink and is let go on its floor (12.8 s); it stands upright.
The kitchen is that of bottle_toy_sink, measured there from three other recordings; its place here from the four coils, the ring in the sink and the pole in both room cameras (1 to 3 px, the pole 9).
Measured: both cups' rims and heights (circles fitted to 1 to 2 px), the turquoise cup, the lemon, the red ball (one camera). Guesses: feet and walls of the cups (2 mm; the jaws read 2.4), weights, room.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

SINK = .0275, .0190, .2220, .1625, -.0702                 # its floor: x0, y0, x1, y1, z on the kitchen
KITCHEN, YAW = (.4762, -.0541, -.1855), -85.7
Z = KITCHEN[2]

scene = dict(
    title='Take the blue cup out of the orange cup and put it into the sink of the toy kitchen', task='blue_cup_out_to_sink', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0022, full=True, points=.005))),
    objects=[
        dict(name='blue', model='crate_toy_cup', at=[.5662, -.3668, Z+.0029], **loose('plastic', .018)),
        dict(name='orange', model=('crate_toy_cup', dict(foot=.0235, rim=.0268, height=.0410, rgb=(.90, .30, .12), handle=True)), at=[.5662, -.3668, Z+.0002], yaw=132.7, **loose('plastic', .014)),
        dict(name='turquoise', model=('crate_toy_cup', dict(foot=.0180, rim=.0225, rgb=(.10, .72, .62))), at=[.6860, -.3990, Z+.0002], **loose('plastic', .018)),
        dict(name='lemon', model=('lemon', dict(width=.043, length=.066)), at=[.6890, -.3100, Z+.0002], yaw=-61.5, **loose('plastic', .030)),
        dict(name='tomato', model='toy_tomato', at=[.5301, .1224, Z+.0002], **loose('plastic', .020)),
        dict(name='kitchen', model=('yellow_kitchen', dict(ground=-.60)), at=list(KITCHEN), yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(ground=round(Z-.60, 4))), at=[0, 0, 0]),
        dict(name='room', model=('rail_lab', dict(ground=round(Z-.60, 4))), at=[0, 0, 0]),
    ],
    views=views('blue_cup_out_to_sink'),
)


def success(r):
    q = r.frame('kitchen')[0].T @ (r.frame('blue')[1]-r.frame('kitchen')[1])
    others = max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('orange', 'turquoise'))
    return dict(in_the_sink=SINK[0]+.01 < q[0] < SINK[2]-.01 and SINK[1]+.01 < q[1] < SINK[3]-.01 and abs(r.points('blue', 'kitchen')[:, 2].min()-SINK[4]) < .006, put_down=r.falls('blue') < 1.3, still=r.speed('blue') < .05,
                orange_cup_stays=others < .08 and r.tilt('orange') < 30, let_go=np.linalg.norm(r.points('blue')-r.frame('hand')[1], axis=1).min() > .02)
