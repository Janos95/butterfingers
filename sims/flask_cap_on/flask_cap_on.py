"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-02/Fri_Jun__2_11%3A47%3A07_2023/recordings/MP4/23404442.mp4 | 0–3.62 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the black cap on the white drinking bottle. Recording: DROID IRIS+7dfa2da3+2023-06-02-11h-47m-07s (15.5 s, a person teleoperates a Franka, CC-BY 4.0).

In the video: at 6.9 s the jaws shut on the carrying bar of the cap that lies on the round table (19 mm); it is lifted, carried over the bottle and set on its neck, still 8 to 10 degrees crooked at 13.9 s,
and drops straight on when it is let go (14 s). It is not screwed on. The sim does the same.

Measured. Bottle and cap by level circles in both room cameras (91 mm wide, neck 57 mm, cap 67 mm), the bar of the cap in the room cameras and the wrist's; the small things by their outlines.
The round table, the room, the cart, the markers are from the same scene as whiteboard_eraser_to_bottle, two minutes later on the same table.
Guessed: the weights (cap 90 g, bottle .43 kg), the inside of the cap (a bore 2.2 mm wider than the neck, 16 mm deep, no thread).
`ready --physics` DOUBTFUL: 27 of 32 with the cap 5 mm and 4 degrees elsewhere (28 wanted): the neck leaves it 1 mm of room all round.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TABLE = -.061
MIDDLE, R = (.3988, -.6240), .399
FLASK = (.5508, -.4707)
SEAT = .2090                                             # height of the collar on which the cap's rim ends

scene = dict(
    title='Put the black cap on the white bottle', task='flask_cap_on', exposure=.35,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0187, full=True, points=.005))),
    objects=[
        dict(name='cap', model='flask_cap', at=[.3672, -.5555, TABLE+.0003], yaw=86., **loose('plastic', .090)),
        dict(name='bottle', model='white_flask', at=[*FLASK, TABLE+.0003], yaw=20., **loose('metal', .430)),
        dict(name='eraser', model='eraser', at=[.2445, -.4003, TABLE+.0003], yaw=146., **loose('foam', .035)),
        dict(name='marker', model='open_marker', at=[.2630, -.4985, TABLE+.0003], yaw=14., **loose('plastic', .013)),
        dict(name='remote', model=('black_remote', dict(size=(.048, .158, .021))), at=[.4860, -.6920, TABLE+.0003], yaw=72.5, **loose('plastic', .090)),
        dict(name='marker_cap', model='black_marker_cap', at=[.2540, -.5640, TABLE+.0003], yaw=-75., **loose('plastic', .003)),
        dict(name='table', model=('oak_round_table', dict(r=R, ground=-.80-TABLE)), at=[*MIDDLE, TABLE]),
        dict(name='room', model='pale_board_room', at=[0, 0, 0]),
        dict(name='stand', model=('marker_black_cart', dict(x1=.165)), at=[0, 0, 0]),
    ],
    views=views('flask_cap_on'),
)


def success(r):
    c, b = r.frame('cap'), r.frame('bottle')
    d = b[0].T @ (c[1]-b[1])
    t = r.track('bottle')
    lean = np.degrees(np.arccos(np.clip(c[0][:, 2] @ b[0][:, 2], -1, 1)))
    return dict(on_the_neck=np.hypot(*d[:2]) < .005 and SEAT-.004 < d[2] < SEAT+.006, straight=lean < 4, bottle_stands=r.tilt('bottle') < 30 and np.linalg.norm(t[-1]-t[0]) < .06,
                put_down=r.falls('cap') < 1., still=r.speed('cap') < .03, released=np.linalg.norm(r.points('cap')-r.frame('hand')[1], axis=1).min() > .04,
                off_mm=1e3*np.hypot(*d[:2]), up_mm=1e3*(d[2]-SEAT), lean=lean)
