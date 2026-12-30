"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2024-01-01/Mon_Jan__1_11%3A16%3A33_2024/recordings/MP4/27432424.mp4 | 0–5.03 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pour sweets out of a clear plastic box into a bowl. Recording: DROID IPRL+edf28ef3+2024-01-01-11h-16m-33s (a person teleoperates a Franka, CC-BY 4.0).

An open box of clear plastic with wrapped sweets stands beside a white bowl on a round black table. One finger dips into the box and stirs the sweets (4 s), the jaws close on the box's rim (7.7 to 8.9 s), lift it
at 9.1 s, carry it over the bowl (14 s) and turn it over: the sweets fall from 17.5 to 20 s. The recording ends at 21.3 s with the empty box in the hand.
Measured in the two room cameras (fitted anew to the arm's outline): table and bowl as circles; the box's rim, 17 cm wide, 6 cm high, with round corners, as one outline fitted to four pictures of two recordings
(half of the edge points within 0.5 px); the jaws stop at 4.9 mm on the rim.
Guessed: weights (box 30 g, sweets 7 g, bowl 0.36 kg), the box's foot. Friction from engine/materials.py.
Not as in the video: 4 sweets instead of about 25 (the engine allows six loose things); the renderer has no clear plastic, the box is pale and solid; the real rim gives a little, this one is stiff.
From outside the sweets are hard to see once they lie in the bowl (its wall hides them); the camera at the hand sees them.
"""
import numpy as np

from models.scenes.dining_table import Table
from engine.materials import MU

T = Table('box_pour', (.8103, -.0799), -.0539, -57, day=3., bins=0)
BOX, TURN, BOWL = (.6021, -.0694), 68.5, (.6628, .1621)
SWEETS = ((.000, .005, 15), (-.030, .020, 100), (.012, -.030, 80), (-.028, -.018, -20))

scene = T.scene('Pour the yellow sweets out of the clear plastic box into the white bowl', .0049, [
    dict(name='box', model='food_box', at=T.at(*BOX, .0002), yaw=TURN, mass=.030, friction=MU['plastic']),
    *(dict(name=f'sweet_{i}', model='wrapped_sweet', at=T.at(BOX[0]+x, BOX[1]+y, .0045), yaw=a, mass=.007, friction=MU['paper']) for i, (x, y, a) in enumerate(SWEETS)),
    dict(name='bowl', model='cereal_bowl', at=T.at(*BOWL, .0002), mass=.36, friction=MU['glaze']),
    dict(name='cloth', model=('flat_towel', dict(corners=((1.20, .0), (1.29, .06), (1.155, .29), (1.045, .226)), thick=.030)), at=T.at(0, 0)),
    dict(name='cup', model='grey_cup', at=T.at(1.174, -.070), yaw=-60),
    dict(name='glass', model='glass_mug', at=T.at(1.137, -.229), yaw=110),
    dict(name='empty_box', model='food_box', at=T.at(.897, -.417), yaw=20),
])


def success(r):
    return in_bowl(r, T.top)


def in_bowl(r, top):
    """The sweets lie in the bowl. The recordings stop 0.5 to 1.3 s after the pour, so one may still roll there: at 0.3 m/s nothing leaves a bowl 7 cm deep."""
    return poured(r, top, 4, 'box', back=False, calm=.3, last=.1)


def poured(r, floor, n, vessel, back=True, calm=.05, last=.5):
    """The sweets lie in the bowl; the bowl stands where it stood; the vessel stands on the towel again, let go (back=False: it stays in the hand). A sweet may still move with `calm` m/s in the `last` seconds."""
    s = [r.points(f'sweet_{i}', of='bowl') for i in range(n)]
    into = [bool(np.hypot(*p.mean(0)[:2]) < .070 and .002 < p[:, 2].min() < .060) for p in s]
    b, v = r.track('bowl'), r.points(vessel)
    out = dict(sweets_in_bowl=all(into), bowl_stays=np.linalg.norm(b[-1]-b[0]) < .03 and r.tilt('bowl') < 5, still=max(r.speed(f'sweet_{i}', last) for i in range(n)) < calm and (r.speed(vessel) < .03 or not back), sweets_in=sum(into))
    if back:
        out.update(mug_stands=r.tilt(vessel) < 5 and -.003 < v[:, 2].min()-floor < .005, released=np.linalg.norm(v-r.frame('hand')[1], axis=1).min() > .03)
    return out
