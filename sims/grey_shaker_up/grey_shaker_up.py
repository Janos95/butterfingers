"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-06-07/Wed_Jun__7_12%3A21%3A46_2023/recordings/MP4/20540549.mp4 | 0–4.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the small grey shaker upright on a round white table. Recording: DROID REAL+4dbb5646+2023-06-07-12h-21m-46s (17 s; a person teleoperates a Franka, CC-BY 4.0).

Our own path for the Franka: the arm cannot repeat the recorded swing.

The shaker lies on its side between a red bowl and a folded cloth. The hand comes down behind it, takes it across just under its wide end (8.3 s, 45 mm), lifts it, swings it up by a quarter turn and
stands it on its narrow end beside the tomato (14 s).
Measured: both room cameras (FINE); the table by its edge (half the points within .9 px; it leans by .008 and -.019 in the arm's frame, taken out of the path); shaker, bowls, mug and pot by circles; the place where the
shaker lies by the wrist camera of the approach, its size by the wide end and the pinhole in it.
Guessed: every weight; the narrow end's shape. The dishes at the far side, the cloth and the pot do not move (fixed). Left out: the coffee beans that lie loose in the bowls (one dark layer there), a small spoon in the mug.
Standing on either end counts: which of them is the shaker's foot cannot be seen.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.1550
END, YAW, RISE = (.5805, -.2417), 127.7, 3.7              # the middle of the wide end, where the axis points from the narrow end to it, and how much it rises
ROLL = 85.


def lying():
    y, a, c = np.radians(YAW), np.radians(RISE), np.radians(ROLL)
    z = np.array([np.cos(y)*np.cos(a), np.sin(y)*np.cos(a), np.sin(a)])
    side = np.cross([0, 0, 1], z); side /= np.linalg.norm(side); up = np.cross(z, side)
    x = np.cos(c)*up+np.sin(c)*side
    R = np.stack([x, np.cross(z, x), z], 1)
    p = np.array([*END, TOP+.0243*np.cos(a)+.0003])-.0745*z
    return dict(at=p.tolist(), quat=mat_quat(R).tolist())


scene = dict(
    title='Stand the grey shaker upright', task='grey_shaker_up', exposure=.5, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.045, full=True))),
    objects=[
        dict(name='shaker', model='small_grey_shaker', **lying(), **loose('plastic', .055)),
        dict(name='tomato', model=('cafe_tomato', dict(r=.0305)), at=[.4743, -.0364, TOP+.0002], yaw=30., **loose('plastic', .045)),
        dict(name='spoon', model=('cafe_black_spoon', dict(length=.332, thin=True)), at=[.5320, .0640, TOP+.0002], yaw=20.9, **loose('plastic', .07), dense=dict(cafe_pot_spoon_black=1.5, cafe_pot_spoon_steel=2.5, cafe_pot_spoon_bowl=.35)),
        dict(name='mug', model=('colander_red_mug', dict(r=.0406, rim=.0452, height=.081)), at=[.6616, .0280, TOP+.0002], yaw=213., **loose('glaze', .26)),
        dict(name='bowl', model=('cafe_red_bowl', dict(r=.0816, height=.055)), at=[.7176, -.1192, TOP+.0001]),
        dict(name='steel_bowl', model=('tripod_steel_bowl', dict(rim=.0944, height=.0764, foot=.045)), at=[.5537, .2274, TOP+.0001]),
        dict(name='pot', model=('cafe_black_pot', dict(r=.1255, height=.098)), at=[.9270, -.2850, TOP+.0001], yaw=22.),
        dict(name='pot_lid', model=('cafe_glass_lid', dict(r=.1270)), at=[.9270, -.2850, TOP+.0983]),
        dict(name='cloth', model=('cafe_cloth', dict(size=(.115, .170), thick=.022)), at=[.4280, -.2930, TOP+.0001], yaw=72.),
        dict(name='tools', model='table_tools', at=[0, 0, TOP+.0001]),
        dict(name='table', model=('cafe_table', dict(r=.4535, ground=-.744)), at=[.6898, -.0260, TOP]),
        dict(name='stand', model='cafe_stand', at=[0, 0, 0]),
        dict(name='crate', model=('crate_boxes', dict(ground=-.90)), at=[0, 0, 0]),
        dict(name='room', model=('cafe_room', dict(ground=-.90, x1=3.0, y1=1.60)), at=[0, 0, 0]),
    ],
    views=views('grey_shaker_up'),
)


def success(r):
    p = r.points('shaker'); low, high = p[:, 2].min()-TOP, p[:, 2].max()-TOP
    return dict(upright=bool(high > .0725 and np.ptp(p[:, 0]) < .056 and np.ptp(p[:, 1]) < .056), on_table=-.003 < low < .004, put_down=r.falls('shaker') < 1.3, still=r.speed('shaker', last=.3) < .03,
                let_go=bool(np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .02), high_mm=1e3*float(high))
