"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-07/Sun_May__7_16%3A20%3A30_2023/recordings/MP4/23897859.mp4 | 0–2.7 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the black mug to the right (as seen from the outside policy camera).
Recording: DROID ILIAD+sbd7d2c6+2023-05-07-16h-20m-30s (a person teleoperates a Franka, CC-BY 4.0).
The Franka descends over the rim of the matte-black mug holding a blue Sharpie on the tan workshop table, closes onto the mug rim at 5.8 to 6.2 s (measured jaw width 6.1 mm), lifts and carries the mug 18 cm cleanly to the right (as seen from the outside policy camera; left in DROID cam 27904255) with the Sharpie riding inside, sets it down and opens at 9.2 to 9.5 s, and retracts cleanly by 11.7 s.
Measured: calibrated room cameras 23897859 and 27904255 (<= 1 px arm fit) give tabletop TOP = -0.056 m, mug rim at z = +0.043 m (height 98 mm, diameter 85 mm), grasp on rim at (0.414, 0.014, 0.025) and release at (0.365, 0.196, 0.031) (188 mm travel, +182 mm along +y / right in outside camera).
Marker, measured: end of the cap and end of the barrel clicked in both room cameras, against the rim in the same pictures: cap 50 mm long, 15.6 mm thick (by its width beside the cap's end in the wrist picture), tip 7.7 cm beside the middle of the mug and 15.5 cm above the table, 41 degrees from the vertical.
Length 148 mm, so that the lower end meets the wall of the mug; the marker that stood here before was 12.4 mm thick, 136 long and stood upright.
Handle of the mug turned by 25 degrees, wrist frames 0 and 30.
The task moves the mug.
In the real mug the lower end stays 4 cm above the bottom; ours slides 2 cm further in and stands there 34 degrees from the vertical: that is where it starts.
Guesses: mug mass (0.28 kg), marker mass (0.020 kg), exact background mat/pot positions.
For the Franka the hand stays 4 mm back (`back`): the recorded Robotiq has longer fingers, and the Franka's palm sat on the rim (1.02 mm of overlap)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.056
MUG_XY = (.4389, .0457)

# Where the marker comes to rest: it slides 2 cm further into our mug than in the real one, where its lower end stays 4 cm above the bottom.
PEN_AT, PEN_QUAT = (.4415, .0540, .0132), (.2909, -.3660, .5000, .7290)

scene = dict(
    title='Move the black mug to the right',
    task='black_mug_right',
    exposure=.45,
    back=.004,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0061, full=True, points=.005))),
    objects=[
        dict(name='table', model='toothbrush_tan_table', at=[0., 0., TOP]),
        dict(name='mug', model='toothbrush_black_cup', at=[MUG_XY[0], MUG_XY[1], TOP + .0003], yaw=50., **loose('glaze', .28)),
        dict(name='sharpie', model=('king_marker', dict(r=.0078)), at=list(PEN_AT), quat=list(PEN_QUAT), **loose('plastic', .020)),
        dict(name='pot', model='toothbrush_small_pot', at=[.545, -.130, TOP + .0003], **loose('metal', .22)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('black_mug_right'),
)


def success(r):
    tr = r.track('mug')
    p0, p = tr[0], tr[-1]
    dy = float(p[1] - p0[1])
    pts = r.points('mug')
    z_min = float(pts[:, 2].min())
    hand_d = float(np.linalg.norm(pts - r.frame('hand')[1], axis=1).min())
    return dict(
        moved_right=dy > .10,
        on_table=TOP - .005 < z_min < TOP + .012,
        upright=r.tilt('mug') < 15,
        still=r.speed('mug') < .02,
        away=hand_d > .08,
        put_down=max(r.falls('mug'), r.falls('sharpie')) < 1.3,
        dy_mm=1e3 * dy,
    )
