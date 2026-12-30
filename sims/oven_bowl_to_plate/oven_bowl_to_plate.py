"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_15%3A56%3A09_2023/recordings/MP4/28451778.mp4 | 0–3.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red bowl out of the open mini oven and put it on the white plate. Recording: DROID TRI+52ca9b6a+2023-10-23-15h-56m-09s (a person teleoperates a Franka, CC-BY 4.0).

The white tiled kitchen of kitchen_lever_shut on another evening, lit only by the tube under the cupboards. The oven's glass door lies open; the bowl stands on the wire rack and sticks out of the front. One jaw goes into it, one below its rim (closed at 8.5 s);
the hand draws it out, over the door, and lets it down onto the plate at 13.6 s.
Cameras: both room cameras fitted to the arm's outline; far from the arm they differ by up to 3 cm along the counter. The bowl's shape (rim flared at 33 degrees) and place come from the wrist camera and agree with the room cameras within 1 cm;
then moved by 6 and 12 mm to the middle of the places from which the recorded hand holds it (it holds from about 25 mm by 25 mm). Counter 3 mm lower than first measured, so that the bowl is not pressed onto the plate.
The bowl hangs up to 23 degrees askew in the jaws at the end, in the video about level. Fixed: the oven, its door (never moved here) and everything around. Guessed: weights (bowl 110 g, plate 420 g), the oven's depth and inside, the room behind the cameras."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

O, YAW = np.array([.507, .607, .075]), 94.7              # where the front edges of both counters meet, in the arm's frame
PLATE = (.6720, .2730)

scene = dict(
    title='Take the red bowl out of the open mini oven and put it on the white plate', task='oven_bowl_to_plate', exposure=1.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0028, full=True, points=.005))),
    objects=[
        dict(name='bowl', model='mini_red_bowl', at=[.7770, .6010, .1392], **loose('plastic', .110)),
        dict(name='plate', model='mini_white_plate', at=[*PLATE, .0752], **loose('glaze', .420)),
        dict(name='oven', model=('white_mini_oven', dict(rack=.0638)), at=[.6446, .6093, .0752], yaw=-20.4),
        dict(name='kitchen', model=('white_sink_room', dict(end=-1.335, night=True)), at=O.tolist(), yaw=YAW),
        dict(name='things', model='evening_things', at=O.tolist(), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.855)), at=[0, 0, 0]),
    ],
    views=views('oven_bowl_to_plate'),
)


def success(r):
    b, p = r.frame('bowl')[1], r.frame('plate')[1]
    off = np.hypot(*(b-p)[:2])
    hand = np.linalg.norm(r.points('bowl')-r.frame('hand')[1], axis=1).min()
    return dict(on_plate=off < .045 and .001 < r.points('bowl')[:, 2].min()-p[2] < .014, upright=r.tilt('bowl') < 30, plate_stays=np.hypot(*(p-r.frame('plate', 0)[1])[:2]) < .06 and r.tilt('plate') < 30 and abs(p[2]-.0752) < .06, put_down=r.falls('bowl') < 2,
                still=max(r.speed(n) for n in ('bowl', 'plate')) < .03, hand_clear=hand > .03, off_mm=1e3*off, high_mm=1e3*(b[2]-p[2]), tilt=r.tilt('bowl'), fall=r.falls('bowl'), hand_mm=1e3*hand)
