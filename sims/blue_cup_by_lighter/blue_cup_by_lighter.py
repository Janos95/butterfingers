"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-16/Mon_Oct_16_14%3A43%3A30_2023/recordings/MP4/29431508.mp4 | 0–3.88 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the blue cup down in front of the green handle of the gas lighter. Recording: DROID TRI+52ca9b6a+2023-10-16-14h-43m-30s (17 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: a light blue cup with two handles stands at the back of a counter of white tiles, beside a big tub. The jaws close over its wall at 9.2 s (5 mm), carry it 26 cm towards the free end and the front of the counter,
turning it, and let go at 13.6 s. DROID's text says "to the left": true in the second room camera only; in the first one, which the sim uses as its outside picture, the place is the near side of the lighter.

Measured in both room cameras: cup (size, start and end), the crossings of the tiles, lighter, bowl, tub. Same counter and cup as two_handle_cup_on_oven, on the same day with the arm in another place.
Guessed: weight of the cup (130 g), the shelf over the counter and the kitchen far away. Left out: a thin wooden stick that lies where the cup is put, the spoon in the bowl.
"""
import json

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled
from tools.run import SIMS

TOP, YAW, ROOM = .0045, -2.1, (.5600, .0960)               # counter: its height, how it is turned, a crossing of its joints
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
END, TIP = np.array([.510, -.030]), np.array([.815, .012])   # the lighter: end of its handle, tip of its tube
ALONG = (TIP-END)/np.linalg.norm(TIP-END)
NEAR = np.array([-ALONG[1], ALONG[0]])                       # from the lighter to the outside camera

EYE = np.array(json.loads(str(np.load(SIMS/'blue_cup_by_lighter/blue_cup_by_lighter.npz')['arm']))['view']['eye'][:2])          # the outside camera


def on(u, v, z=0.):
    """Point given in the frame of the counter."""
    return [float(ROOM[0]+C*u-S*v), float(ROOM[1]+S*u+C*v), TOP+z]


scene = dict(
    title='Put the blue cup down in front of the green handle of the gas lighter', task='blue_cup_by_lighter', exposure=-.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0046, full=True, points=.005))), then=dict(seconds=1., move=(0, 0, 0)),
    objects=[
        dict(name='cup', model='two_handle_cup', at=[.8450, .0770, TOP+.0002], yaw=0, **loose('plastic', .13)),
        dict(name='bowl', model='clay_bowl', at=[.7060, -.1510, TOP+.0002], **loose('glaze', .28)),
        dict(name='lighter', model='gas_lighter', at=[*map(float, END), TOP], yaw=float(np.degrees(np.arctan2(ALONG[1], ALONG[0]))), **loose('plastic', .060)),
        dict(name='things', model=('window_kitchen_things', dict(oven=False)), at=on(0, 0), yaw=YAW),
        dict(name='kitchen', model='tiled_kitchen', at=on(0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.90)), at=[0, 0, 0]),
    ],
    views=views('blue_cup_by_lighter'),
)


def success(r):
    R, t = r.frame('lighter')
    p = r.frame('cup')[1]
    along, near = (p-t)[:2]@R[:2, 0], (p-t)[:2]@R[:2, 1]
    eye = (EYE-t[:2])@R[:2, :2]
    behind = along-near*(eye[0]-along)/(eye[1]-near)      # the part of the lighter that the outside picture shows right above the cup; the green handle is .165 long
    hand = np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min()
    moved = np.linalg.norm(r.track('lighter')[-1]-r.track('lighter')[0])
    return dict(before_the_handle=(-.010 < along < .170 or 0 < behind < .165) and .060 < near < .300, on_the_counter=abs(r.points('cup')[:, 2].min()-TOP) < .004, upright=settled(r, 'cup'), put_down=r.falls('cup') < 1.3, still=r.speed('cup') < .03, released=hand > .03, lighter_stays=moved < .06,
                along_mm=1e3*along, behind_mm=1e3*behind, near_mm=1e3*near, low_mm=1e3*(p[2]-TOP), tilt=r.tilt('cup'), falls=r.falls('cup'), hand_mm=1e3*hand, lighter_mm=1e3*moved)
