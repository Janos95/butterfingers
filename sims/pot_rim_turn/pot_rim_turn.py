"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-05-30/Tue_May_30_15%3A04%3A00_2023/recordings/MP4/20521388.mp4 | 0–4.723 s (47 fps video, 3.1× the robot’s speed) | Licence: CC BY 4.0

Turn a toy pot by an eighth of a turn on its burner, held by the rim. Recording: DROID RAIL+d027f2ae+2023-05-30-15h-04m-00s (a person teleoperates a Franka, CC-BY 4.0).

One jaw goes into the pot, one stays outside; they close on the rim between the handles, lift the pot, turn it, set it down on the same burner and open.
Turned by 46 degrees here, by 46 in the video (the handles' directions in both room cameras, to about 6).
Measured: the whole kitchen (sizes of counter, sink, burners, dials, shelves, tower) from clicks in the three cameras of three recordings. Its place and the poses of both room cameras from one fit (1 to 2 px;
the poses are in the .npz): clicks in this recording and in one made a minute later with nothing moved but the pot, and the hand's outline in 53 pictures of both. Pot and handles from their outlines in both
room cameras, before and after, to about 1 px.
Guesses: weights, the pot's wall (6.5 mm at the band under the rim; the jaws read 6), what lies in the orange bowl (roughly), the hanging spoons (left out), the room.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

COIL = .0105                                            # height of the burners' coils
KITCHEN, YAW = (.4875, .0375, -.2427), -86.12
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
POT = -.0786, .0726
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0055, full=True, points=.005)))


def at(x, y, z=0.):
    """A place on the kitchen: x to the right and y to the back from the front left corner of the sink, z above the counter."""
    return [round(float(KITCHEN[0]+c*x-s*y), 4), round(float(KITCHEN[1]+s*x+c*y), 4), round(KITCHEN[2]+z, 4)]


scene = dict(
    title='Turn the cream toy pot on its burner by an eighth of a turn', task='pot_rim_turn', exposure=.4, arm=HAND,
    objects=[
        dict(name='pot', model='milk_cream_pot', at=at(*POT, COIL+.0001), yaw=YAW+92, **loose('plastic', .07)),
        dict(name='leopard', model='leopard', at=at(.1310, .1075, -.0702+.0002), yaw=YAW+80, **loose('cloth', .012)),
        dict(name='bowl', model='milk_orange_bowl', at=at(-.2363, .0713, COIL+.0001), yaw=YAW, **loose('plastic', .06)),
        dict(name='kitchen', model=('yellow_kitchen', dict(ground=-.60)), at=at(0, 0), yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(ground=round(KITCHEN[2]-.60, 4))), at=[0, 0, 0]),
        dict(name='room', model=('rail_lab', dict(ground=round(KITCHEN[2]-.60, 4))), at=[0, 0, 0]),
    ],
    views=views('pot_rim_turn'),
)


def success(r):
    (a, p), (b, q), k = r.frame('pot', 0), r.frame('pot'), r.frame('kitchen')[0]
    turned = np.degrees(np.arccos(np.clip(a[:, 0] @ b[:, 0], -1, 1)))
    return dict(turned=30 < turned < 60, on_the_burner=np.hypot(*(q-p)[:2]) < .035 and abs(q[2]-p[2]) < .012, upright=r.tilt('pot') < 8, still=r.speed('pot') < .05,
                let_go=np.linalg.norm(r.points('pot')-r.frame('hand')[1], axis=1).min() > .02, turned_deg=turned, tilt_deg=r.tilt('pot'))
