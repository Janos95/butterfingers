"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-09-22/Fri_Sep_22_17%3A40%3A49_2023/recordings/MP4/27432424.mp4 | 0–3.55 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a mug out of its place in the dishwasher basket and put it down two places to the right. Recording: DROID IPRL+w026bb9b+2023-09-22-17h-40m-49s (a person teleoperates a Franka, CC-BY 4.0).

A white mug stands upside down in the pulled-out upper basket of a dishwasher; the hand takes it by its handle, lifts it over a row of tines and puts it down in the next lane on the right.
Sizes: the mug (82 x 96 mm) and its lean from its outline in both room cameras (misses 1 px); every wire and tine of the basket from 100 crossings seen by room camera 1 and by the wrist
camera while the arm rested (3 mm), the row of long tines from four frames of the wrist camera in 18h32 (4 px); the basket's floor from tines and plates (10 mm); the sloping shelf 3 mm higher than
the wrist camera said, and the mug at rest on it 7 mm lower than its outline (with both at the outline's height a Franka's shorter pads reach past the handle). The mug ends within 15 mm of its place in the video.
Kept fixed: the basket (it rolls in reality), the plate and the jar in it, two plates on the counter. Guessed: the mug's weight (280 g, from its volume), the lower basket.
ready --physics: DOUBTFUL, 20/32 with the mug off by 5 mm and 4 deg: it stands between wires, there is little room beside it.
Tuned: nothing; the handle's strap is 15 mm wide, as the recorded jaws say."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose

R, _ = base('mug_rack_move')
O, YAW = np.array([1.2032, .2927, .0539]), -51.83              # the counter's front corner at the stove, in the arm's frame
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
put = lambda x, y, z: [float(v) for v in R @ (O+[C*x-S*y, S*x+C*y, z])]      # a point of the kitchen frame

K = R @ np.array([[C, -S, 0], [S, C, 0], [0, 0, 1.]])


def stood(centre, axis, down, turn=0.):
    """Place and turn of a round thing: `centre` of its top circle and its `axis` in the kitchen frame, its origin `down` below on the axis."""
    n = np.array(axis, float)/np.linalg.norm(axis)
    a = np.radians(turn)
    x = np.array([np.cos(a), np.sin(a), 0.])
    x = (x-n*(x @ n))/np.linalg.norm(x-n*(x @ n))
    return dict(at=put(*(np.array(centre)-down*n)), quat=mat_quat(K @ np.stack([x, np.cross(n, x), n], 1)).tolist())


scene = dict(
    title="Move the mug over the row of tines on the robot's side of it into the next row of the dishwasher basket, and keep it upside down", task='mug_rack_move', exposure=0., arm=dict(arm(), hand=('robotiq_hand', dict(grip=.015, full=True))), real={'mug': .121},
    objects=[
        dict(name='mug', model='white_kitchen_mug', at=[.6316, -.0135, -.2411], quat=[.05997, .04504, .93636, .34292], **loose('glaze', .28)),
        dict(name='rack', model=('washer_rack', dict(shelf=.003)), at=put(0, 0, 0), yaw=YAW),
        dict(name='plate', model='white_rim_plate', **stood((-.3232, -.7209, -.2241), (1, 0, .244), .0173)),
        dict(name='plate_2', model='white_rim_plate', at=put(.1289, -.6907, .0003), yaw=YAW),
        dict(name='plate_3', model='white_rim_plate', at=put(.1164, -.6826, .0130), yaw=YAW),
        dict(name='jar', model='clear_jar', at=put(-.33, -.5455, -.309), yaw=0),
        dict(name='kitchen', model='open_kitchen', at=put(0, 0, 0), yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('mug_rack_move'),
)


def success(r):
    o, mug = np.array(put(0, 0, 0)), r.points('mug')                                  # all points of the mug at the end
    place = lambda t: ((r.track('mug')[t]-o) @ K)[:3]                                 # the middle of its rim in the kitchen's frame, now and at the start
    a, b, low = place(0), place(-1), ((mug-o) @ K)[:, 2].min()
    hand = np.linalg.norm(mug-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('mug') < 1., right=-.800 < b[1] < -.695, back=abs(b[0]-a[0]) < .16, on_wires=-.330 < low < -.290, upside_down=r.tilt('mug') < 20,
                still=r.speed('mug') < .02, released=hand > .06, moved_mm=1e3*(a[1]-b[1]), low_mm=1e3*low, tilt_deg=r.tilt('mug'), hand_mm=1e3*hand)
