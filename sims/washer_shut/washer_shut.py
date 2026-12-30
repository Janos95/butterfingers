"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-17/Mon_Jul_17_10%3A55%3A34_2023/recordings/MP4/23404442.mp4 | 0–1.633 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the half open door of a washing machine shut. Recording: DROID IRIS+938130c4+2023-07-17-10h-55m-34s (a person teleoperates a Franka, CC-BY 4.0).

The left one of three front loaders stands open by 28 degrees. The open hand comes down behind the door's free edge and swings it shut (2.5 to 5 s), then rises; no gripping.
The machines and the room are those of the other sims in this laundry. Measured here: the place of the left machine on the corners of its panel (1 to 5 px in the first room camera, up to 12 in the second, whose calibration is
doubtful), the door's angle on the outer edge of its ring in both (28.5 degrees). The jug, blanket and towel on top to 1 to 3 cm.
Guesses: the door's weight (5 kg) and its plain hinge; there is no latch, shut and at rest counts (under 4 degrees). The door opens to 33 degrees at most here: further on it would meet the arm's stand, so there is no sister sim that opens it.
Weak: any jaws can push, a fist too; the hand 5 cm aside passes as well."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge

AT, YAW = np.array([.5560, .0600, 0]), -83.8             # middle of the left washer's front, the way out of it


def beside(s):
    """Middle of the front of a washer s metres further to the right."""
    a = np.radians(YAW)
    return [round(float(AT[0]+s*np.cos(a)), 4), round(float(AT[1]+s*np.sin(a)), 4), 0]


def room():
    """The room was measured with the middle washer's front at (.5275, -.0245), facing -90 degrees."""
    a, m = np.radians(YAW+90), beside(.690)
    x, y = -.5275, .0245
    return [round(float(m[0]+x*np.cos(a)-y*np.sin(a)), 4), round(float(m[1]+x*np.sin(a)+y*np.cos(a)), 4), 0]


scene = dict(
    title='Close the open door of the washing machine', task='washer_shut', exposure=0., arm=arm(wrist=IRIS),
    objects=[
        dict(name='washer', model=('white_washer', dict(number=7, code='ICL 434', tray=0.)), at=AT.tolist(), yaw=YAW, joints=dict(door=hinge(5., .58, angle=28.5, limits=[0., .58]))),
        dict(name='middle', model=('white_washer', dict(number=8, code='ICL 436', word='', door=0., tray=0.)), at=beside(.690), yaw=YAW),
        dict(name='right', model=('white_washer', dict(number=9, code='ICL 438', word='', door=0., tray=0.)), at=beside(1.380), yaw=YAW),
        dict(name='things', model='office_wash_things', at=[*AT[:2].tolist(), .3602], yaw=YAW),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
        dict(name='room', model='brown_laundry', at=room(), yaw=YAW+90),
    ],
    views=views('washer_shut'), start_over='path start', real={'washer/door': 28.},
)


def success(r):
    q = r.angle('washer/door')
    return dict(door_shut=q < 4, still=abs(q-r.angle('washer/door', -min(30, len(r.states)))) < 1.5, door_deg=q)
