"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-18/Tue_Jul_18_22%3A56%3A18_2023/recordings/MP4/23404442.mp4 | 0–8.233 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a bowl out of the upper rack and stand it on the counter. Recording: DROID IRIS+226b9f35+2023-07-18-22h-56m-18s (a person teleoperates a Franka, CC-BY 4.0).

The hand starts 34 cm away, over the edge of the counter. The bowl stands on its rim between two wires in the upper level of a dish rack; the jaws take the rim, draw the bowl out between plates and mugs,
carry it down and round, press its foot on the counter and open; it falls flat by the last 20 degrees, as in the video.
Measured with both room cameras: the bowl (182 mm wide, 47 mm high) as it lies in the closed jaws and as it stands at the end, the counter's top and front edges, sink, rack with its bars and trays, walls,
cupboards, tap, soap, white mug (loose; the hand touches it at the end, in the video too).
Guesses: the bowl's weight (220 g) and its wall, 7.4 mm where the real one has about 4: the recorded jaws stood 6 to 7 mm apart, and a thinner wall swung in ours; the bowl stands 4 mm nearer to the hand than measured.
The wires it stands on are placed to fit it. The dishes beside it stand still and a little further off than the real ones.
Weak: the bowl stands 15 mm beside its real end place. The physics check says DOUBTFUL: start 25/32 with the bowl off by 5 mm and 4 deg (it stands loosely between two wires and leans on two prongs).
Only 25 wide starts: the rack holds the bowl in its place.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

Z = -.0300                                               # the counter's top
RIM, AXIS, HIGH = np.array([.7948, .2123, .3677]), np.array([-.113, -.952, .284]), .0470      # the middle of the bowl's rim and where its mouth looks, from the way it lies in the closed jaws


def lying():
    z = AXIS/np.linalg.norm(AXIS)
    x = np.cross([0, 0, 1.], z)
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def quat(m):
    w = np.sqrt(1+np.trace(m))/2
    return [float(x) for x in ((m[2, 1]-m[1, 2])/(4*w), (m[0, 2]-m[2, 0])/(4*w), (m[1, 0]-m[0, 1])/(4*w), w)]


HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0048, full=True, points=.005)))

scene = dict(
    title='Take the white bowl out of the upper rack and stand it on the counter', task='bowl_off_upper_rack', exposure=.1, arm=HAND,
    objects=[
        dict(name='bowl', model='pencil_soup_bowl', at=[float(x) for x in RIM-HIGH*lying()[:, 2]], quat=quat(lying()), **loose('glass', .22)),
        dict(name='mug', model='white_tall_mug', at=[.575, .270, Z+.0002], yaw=192, **loose('glaze', .30)),
        dict(name='room', model='rack_kitchen', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('bowl_off_upper_rack'),
)


def success(r):
    p = r.points('bowl')
    return dict(on_counter=abs(p[:, 2].min()-Z) < .004, upright=r.tilt('bowl') < 4, put_down=r.falls('bowl') < 1., still=r.speed('bowl') < .05, let_go=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .02)
