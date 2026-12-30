"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-30/Tue_May_30_16%3A17%3A25_2023/recordings/MP4/20540549.mp4 | 0–3.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the brown egg into the small steel pan. Recording: DROID REAL+4dbb5646+2023-05-30-16h-17m-25s (a person teleoperates a Franka, CC-BY 4.0).

A toy egg lies on a round white table beside a small low pan. The jaws take it across (8.2 s, 45 mm), lift it over the pan's rim (10 s), let it down into the pan (12.4 s), open and close once more
and push it a little (13.5 s), then the hand rises.
Measured: table (height, middle, radius), pan, mug, both pots: circles in both room cameras (.5 to 2 mm, mug 3 mm); egg, fork, shaker, handles: the same spots in both.
Guesses: masses; the egg has a flat spot of a few mm so that it lies still; the room is that of another recording of the same laboratory, turned to fit the skirting. The two pots with lids are fixed. The print on the mug is ours."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -.1440
LENS = [.0371, -.0755, .1386, -.0022, .9855, .1697, -.0069], 366.8, 0.
Z = TABLE+.0003

scene = dict(
    title='Put the brown egg into the small steel pan', task='egg_in_steel_pan', exposure=.3,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0450, full=True, points=.005))),
    objects=[
        dict(name='egg', model=('hen_egg', dict(width=.0450, length=.0600, rgb=(.80, .50, .22))), at=[.5095, .1200, Z], yaw=28., **loose('plastic', .040)),
        dict(name='pan', model='marker_steel_pan', at=[.5815, .1980, Z], yaw=152., **loose('metal', .090)),
        dict(name='mug', model='print_mug', at=[.6646, .0571, Z], yaw=11.6, **loose('glaze', .330)),
        dict(name='fork', model=('red_fork', dict(length=.184)), at=[.5655, -.0060, Z], yaw=55.9, **loose('metal', .045)),
        dict(name='shaker', model='marker_grey_shaker', at=[.5830, -.0775, Z], **loose('plastic', .060)),
        dict(name='pot', model='marker_steel_pot', at=[.7025, -.1070, Z], yaw=64.4),
        dict(name='low_pot', model=('marker_steel_pot', dict(r=.0515, height=.043)), at=[.5342, -.2018, Z], yaw=-12.5),
        dict(name='table', model=('pot_table', dict(ground=-.726)), at=[.6990, -.0080, TABLE]),
        dict(name='room', model=('marker_room', dict(ground=-.87, h=1.80)), at=[.570, -.590, 0], yaw=18.5),
        dict(name='stand', model=('robot_stand', dict(ground=-.87)), at=[0, 0, 0]),
    ],
    views=views('egg_in_steel_pan'),
)


def success(r):
    p, t = r.points('egg', of='pan'), r.track('pan')
    low, mid = p[:, 2].min(), p.mean(0)
    return dict(in_the_pan=bool(np.hypot(*mid[:2]) < .033 and 0 < low < .012), pan_stays=bool(r.tilt('pan') < 30 and np.linalg.norm((t[-1]-t[0])[:2]) < .06), put_down=r.falls('egg') < 1.,
                still=max(r.speed('egg'), r.speed('pan')) < .03, released=np.linalg.norm(r.points('egg')-r.frame('hand')[1], axis=1).min() > .03, off_mm=1e3*np.hypot(*mid[:2]), low_mm=1e3*low)
