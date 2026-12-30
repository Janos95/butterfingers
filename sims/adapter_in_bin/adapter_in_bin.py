"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-10-15/Sun_Oct_15_19%3A49%3A39_2023/recordings/MP4/22008760.mp4 | 0–2.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the white adapter in the grey bin on the shelf. Recording: DROID AUTOLab+5d05c5aa+2023-10-15-19h-49m-39s (10 s; a person teleoperates a Franka, CC-BY 4.0).

The jaws close on the lying adapter (4.8 s, 17 mm) and turn it by 16 degrees to their own direction, lift it, tip it up and let it fall 6 cm onto the bags in the bin (8.1 s). The whole path is replayed.
Measured: the adapter (66 x 17 x 29 mm) by its edges in both room cameras and two wrist pictures, the bin's front, the shelf and what stands beside by points seen from both sides; cameras and hand agree
within 1 mm at the grip.
Guesses: the adapter's weight (50 g), the bin's depth, the heap of bags, packets and cables in it: one stiff piece here. Not there: the adapter's short lead with its plug, the mesh doors' pattern, the tablet
beside the cabinet, the orange box on the arm; drill, charger and boxes are"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

BOARD = .2450                                                   # the shelf's upper side
BIN, TURN = np.array([.9520, .0060]), -5.
c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))

scene = dict(
    title='Put the white adapter in the grey bin on the shelf', task='adapter_in_bin', exposure=.85,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.016, full=True, points=.005))),
    objects=[
        dict(name='adapter', model='white_adapter', at=[.7378, .0480, BOARD+.0002], yaw=-38.6, **loose('plastic', .05)),
        dict(name='bin', model='hopper', at=[*map(float, BIN), BOARD+.0002], yaw=TURN),
        dict(name='cabinet', model='steel_cabinet', at=[.6870, .1050, BOARD], yaw=.7),
        dict(name='stand', model=('robot_stand', dict(ground=round(BOARD-1., 4))), at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('adapter_in_bin'),
)


def success(r):
    p = r.points('adapter')
    q = (p[:, :2]-BIN) @ np.array([[c, -s], [s, c]])
    return dict(in_bin=np.abs(q[:, 0]).max() < .131 and np.abs(q[:, 1]).max() < .100 and p[:, 2].mean() < BOARD+.150, put_down=r.falls('adapter') < 1.2,
                hand_away=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04, still=r.speed('adapter', last=.4) < .03)
