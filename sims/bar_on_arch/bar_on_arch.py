"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-06-20/Tue_Jun_20_16%3A56%3A21_2023/recordings/MP4/20521388.mp4 | 0–2.433 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the flat wooden block on top of the wooden arch. Recording: DROID RAIL+d027f2ae+2023-06-20-16h-56m-21s (a person teleoperates a Franka, CC-BY 4.0).

A flat block of plain wood lies on a cherry desk beside an arch of the same wood; a cube, a cross and an L-shaped block stand further off. The gripper takes the flat block over its long side (5.3 s,
60 mm between the jaws), lifts it, sets it along the arch's top (9.5 s) and goes up.

Measured: sizes and places from 52 corners seen by both room cameras, most of them 1 to 3 pixels off: arch 60 x 28.5 x 29 mm, flat block 60 x 28.5 x 14.5 mm, cube 28.5 mm; the desk's top 20.5 mm below the arm's foot; the recorded
hand lags its command by at most 1.6 mm. The jaws' recorded gap agrees with the 60 mm.
Guesses: the wood's weight (650 kg per cubic metre) and friction, the arch's gate behind what the cameras see, the undersides. The room is only roughly alike: another shelf and bench, no cables on the cart.
The success rule asks for the flat block lying flat and along the arch, its middle within 20 mm of the arch's, put down and not dropped, and the arch still where it was within 30 mm.
Weak: with the hands 3 mm off the Franka does it in 22 of 32 tries, the recorded hand in all 32; with the flat block 5 mm and 4 degrees off its place 24 of 32 (`ready --physics`: DOUBTFUL).
All ten failed tries had the hand 1.3 to 3 mm off towards -y, so the block may lie a few millimetres further to -y in reality; its place was left as measured.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0205
H, L, W = .0290, .0600, .0285                            # the arch's height, both blocks' length and width
FLAT = .0145


def block(name, kind, x, y, yaw, **size):
    s = dict(dict(L=L, W=W, H=FLAT), **size)
    v = dict(bar=1., arch=.76, ell=1.24, plus=.55, cube=1.)[kind]*s['L']*s['W']*s['H']
    return dict(name=name, model=('maple_block', dict(kind=kind, **size)), at=[x, y, TOP+.0002], yaw=yaw, **loose('wood', round(650*v, 4)))


scene = dict(
    title='Put the flat wooden block on top of the wooden arch', task='bar_on_arch', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=L, full=True, points=.005))),
    objects=[
        block('bar', 'bar', .6002, .0864, 87.3), block('arch', 'arch', .6340, .1246, 94.0, H=H), block('cube', 'cube', .4965, .0984, 53.7, L=.0285, H=.0285), block('ell', 'ell', .6540, -.1306, 273.8),
        block('plus', 'plus', .5390, -.1235, 25., L=.0370, W=.0370, H=.0270),
        dict(name='desk', model=('cherry_desk', dict(size=(.350, .599), card=.158, plank=(.410, .586, .0225))), at=[.4294, -.2888, TOP], yaw=3.26),
        dict(name='shelf', model=('maple_shelf', dict(size=(.150, .460))), at=[.5253, -.2132, TOP-.42], yaw=3.26),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.105, .105))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('bar_on_arch'),
)


def success(r):
    p, q = r.frame('bar'), r.frame('arch')
    off = p[1]-q[1]
    return dict(on_arch=np.linalg.norm(off[:2]) < .020 and abs(r.points('bar')[:, 2].min()-q[1][2]-H) < .003, flat=abs(p[0][2, 2]) > np.cos(np.radians(4)) and r.tilt('arch') < 4,
                arch_stays=np.linalg.norm(q[1]-r.frame('arch', 0)[1]) < .03, put_down=r.falls('bar') < 1., still=max(r.speed('bar', last=.4), r.speed('arch', last=.4)) < .02,
                hand_clear=np.linalg.norm(r.points('bar')-r.frame('hand')[1], axis=1).min() > .03)
