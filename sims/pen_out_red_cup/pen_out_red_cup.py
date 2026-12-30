"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-04-29/Sat_Apr_29_17%3A32%3A56_2023/recordings/MP4/23748752.mp4 | 0–2.333 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the pen out of the red cup. Recording: DROID PennPAL+06b0ffa5+2023-04-29-17h-32m-56s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The hand closes across the blue cap of the Sharpie leaning inside the black-and-red ceramic mug
(5.7-6.1 s, 13.0 mm), lifts it straight out of the mug, moves it to the speckled lab table, and opens (8.7-9.0 s) to set it down. Mug rim
(86 mm diameter, 90 mm tall), base, handle, and leaning pen were triangulated in both room cameras (0.3-1.2 mm residual). Recording ends
shortly after release; the arm waits 1.2 s so the pen stops rolling. Guesses: mug mass (0.34 kg), Sharpie mass (0.012 kg); glaze and
plastic friction with rolling resistance from engine/materials.py.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import taken

TOP = -.057
CUP = (.458, -.124)


def along_z(d):
    """Quaternion (xyzw) rotating local +z to unit vector d."""
    d = np.asarray(d, float)
    d = d/np.linalg.norm(d)
    z = np.array([0., 0., 1.])
    v = np.cross(z, d)
    w = 1.+float(np.dot(z, d))
    q = np.array([v[0], v[1], v[2], w])
    return [float(x) for x in q/np.linalg.norm(q)]


_U = np.array([.054, -.026, .098])
_U = _U/np.linalg.norm(_U)
_BOT = np.array([.441, -.114, TOP+.0145])
_MID = _BOT+.069*_U

scene = dict(
    title='Take the pen out of the red cup and lay it on the table',
    task='pen_out_red_cup',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0130, full=True, points=.005))),
    objects=[
        dict(name='table', model=('speckled_table', dict(props='cup')), at=[0, 0, TOP]),
        dict(name='cup', model='black_red_cup', at=[*CUP, TOP+.0003], yaw=-37, **loose('glaze', .34)),
        dict(name='pen', model='conference_sharpie', at=_MID.tolist(), quat=along_z(_U), **loose('plastic', .012)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    then=dict(seconds=1.2, move=(0, 0, .02)),
    views=views('pen_out_red_cup'),
)


def success(r):
    cp = r.points('cup')
    pp = r.points('pen')
    c_ctr = r.frame('cup')[1]
    out = float(np.hypot(*(pp[:, :2]-c_ctr[:2]).T).min())
    z_min = float(pp[:, 2].min()-TOP)
    z_max = float(pp[:, 2].max()-TOP)
    hand_d = float(np.linalg.norm(pp-r.frame('hand')[1], axis=1).min())
    return dict(
        put_down=r.falls('pen') < 1.,
        pen_out=out > .050,
        taken=taken(r, 'pen'),                              # not knocked out
        pen_on_table=-.003 < z_min < .015 and z_max < .035,
        cup_stands=r.tilt('cup') < 30 and abs(float(cp[:, 2].min())-TOP) < .06,
        released=hand_d > .03,
        still=r.speed('pen') < .05 and r.speed('cup') < .02,
        out_mm=1e3*out,
        z_mm=1e3*z_min,
        hand_mm=1e3*hand_d,
    )
