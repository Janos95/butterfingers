"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-29/Wed_Nov_29_18%3A47%3A30_2023/recordings/MP4/23804457.mp4 | 0–6.583 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pick up the lying yellow-green plastic cup and stand it upright on the counter. Recording: DROID WEIRD+30c3da59+2023-11-29-18h-47m-30s (a person teleoperates a Franka, CC-BY 4.0).

A lime-yellow plastic cup starts lying on its side on the dark-grey hallway counter. The robot reaches down, inserts one
finger into the open mouth and pinches the cup's upper rim (13.3-14.0 s, recorded jaw width 6.4 mm), lifts and turns the
cup upright while carrying it ~19 cm left/forward, sets it upright on the counter (24.0 s), opens its jaws cleanly
(24.9-25.5 s), and retracts upward through 27.8 s.

Measured (24 Dec, again): both room cameras fitted together (0.5 px at 13 things clicked in both pictures, 0.4 degrees and 10 mm from the two fits apart); the room's upright edges give the counter's
slope .020, -.007 (the first version: .010, -.060). Counter 71.5 mm above the arm's foot, its front edge turned by -5.7 degrees (it was 28). The cup from its outline lying (frame 3) and standing (frame 385) at once,
to 0.5 px: 78 mm wide at the mouth, 56 at the foot, 80 high; it starts at (.7315, -.1098), the mouth towards -86 degrees, and ends at (.581, .047). Bowls, basket (oval) and button by their rims.
Physics: loose('plastic', 0.06) from engine/materials.py; cup wall 2.2 mm with dense <=4 mm mesh spacing and
robotiq_hand(..., points=.005).
Ready --physics: DOUBTFUL yellow_cup_up: start 24/32 with the cup off by 5 mm and 4 deg; friction x1.5: 1/8 (thin rim pinch on lying cup is naturally sensitive to 5 mm / 1.5x friction shifts; standard materials.loose() kept untuned).
Guesses: exact weight of thin plastic cup (60 g) and clutter props, daylight hallway window/furniture beyond counter.
Not there: the yellow knitted cloth, the plush toy, the white clip under the cup's foot, papers, carrot, red cup.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose
from engine.success import between

LEAN = base('yellow_cup_up')[0]
TOP, YAW = .0715, -5.7


def at(x, y, z=0.):
    return [x, y, TOP + z]


def lying_quat(mouth_yaw_deg, taper_deg=7.1):
    """Quaternion placing cup lying on its side with mouth pointing along `mouth_yaw_deg` (0=+x, -90=-y).
    In cup local frame, +z is bottom->mouth. Rotate +z to horizontal (mouth_yaw_deg) tilted up by taper_deg."""
    a = np.radians(mouth_yaw_deg)
    t = np.radians(taper_deg)
    z_axis = np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t)])
    # Keep cup local -x pointing downward toward table
    up = np.array([0., 0., 1.])
    y_axis = np.cross(z_axis, up)
    y_axis /= np.linalg.norm(y_axis)
    x_axis = np.cross(y_axis, z_axis)
    R = np.column_stack([x_axis, y_axis, z_axis])
    return mat_quat(R).tolist()


CUP_BASE = (.7315, -.1098, TOP + .0289)

scene = dict(
    title='Pick up the yellow cup and stand it upright on the counter',
    task='yellow_cup_up',
    exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.006, full=True, points=.005))),
    real={'cup': .17},
    objects=[
        dict(name='counter', model=('hall_counter', dict(with_drawer=False, daylight=True, depth=.94)),
             at=[.212, 0, TOP], yaw=YAW),
        dict(name='cup', model=('hall_yellow_cup', dict(r=.0392, foot=.0282, height=.0800)), at=list(CUP_BASE),
             quat=lying_quat(-85.8, 7.9), **loose('plastic', .06)),
        dict(name='green_bowl', model=('toaster_bowl', dict(r=.0585, foot=.040, height=.0480, rgb=(.14, .68, .22))),
             at=at(.7225, .0665, .0003), **loose('plastic', .09)),
        dict(name='button', model='orange_btn', at=at(.8360, .0085, .0003), yaw=-37.,
             **loose('plastic', .25)),
        dict(name='lime_bowl', model=('toaster_bowl', dict(r=.092, foot=.052, height=.089, rgb=(.48, .72, .14))),
             at=at(.6675, .3595, .0003), **loose('plastic', .18)),
        dict(name='basket', model=('tan_basket', dict(r=.114, foot=.080, height=.056, narrow=.685)), at=at(.3915, .2835, .0003), yaw=121., **loose('wood', .12)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('yellow_cup_up'),
)


def success(r):
    p = r.frame('cup')[1]
    p0 = r.frame('cup', 0)[1]
    tilt = r.tilt('cup')
    moved = float(np.linalg.norm(p[:2] - p0[:2]))
    pts = r.points('cup')
    # A grip around the whole cup leaves the pad midpoint in empty space.
    # Require both jaws on the cup while even its lowest point is lifted.
    low = r.points('cup', i=0)[:, 2].min()
    taken = any(r.points('cup', i=i)[:, 2].min() > low+.015 and between(r, 'cup', r.states[i])
                for i in range(0, len(r.states), 5))
    return dict(
        upright=tilt < 12.,
        on_counter=TOP - .008 < p[2] < TOP + .012,
        taken=taken,
        released=float(np.linalg.norm(pts - r.frame('hand')[1], axis=1).min()) > .05,
        put_down=r.falls('cup') < 1.,
        still=r.speed('cup') < .02,
        others_stand=all(r.tilt(n) < 30 for n in ('green_bowl', 'button', 'lime_bowl', 'basket')),
        tilt_deg=tilt,
        moved_cm=100 * moved,
    )
# things: hall_yellow_cup, yellow cup, k
