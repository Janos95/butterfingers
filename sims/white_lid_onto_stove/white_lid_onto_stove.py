"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-01/Sat_Jul__1_15%3A07%3A24_2023/recordings/MP4/23404442.mp4 | 0–3.73 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the white lid off the pot and lay it on the stove. Recording: DROID IRIS+85a5958f+2023-07-01-15h-07m-24s (15.9 s; a person teleoperates a Franka, CC-BY 4.0).
The kitchen of stove_knob, but the arm stood elsewhere, so the kitchen's place was fitted anew from 13 points (knobs, corners of stove and counter): 45.7 degrees, counter 121 mm over the arm's foot.

The hand comes straight down with one finger on each side of the lid's steel strap (shut at 6.3 s), lifts the lid (from 6.9 s) while it already moves sideways, carries it 23 cm to the middle grate and
lets go at 14 s.
Measured in both room cameras: lid (r 103 mm) at the start and at the end, the pan under it, the strap's direction (110 degrees in the kitchen's axes) and height; the board's corners, cork, kettle and basket by
points. The blue casserole is seen well by one camera only. All 37 places of lid and pan within 5 mm of the measured one pass, with both hands.
First run failed: a sharp ring 4 mm deep under the lid caught on the pan's wall, the pan was lifted and the lid tipped in the hand. In the video it slides over the rim without a jerk, so the ring now has a
round outer edge and .5 mm more play; the ring itself is not seen in the video. Guesses: that ring, masses (pan with food 1.7 kg, lid .45 kg), friction.
The pan's rice and broccoli belong to it; board and what lies on it are one still thing, its clear cup is drawn white; the wooden spatula lies flat 6 mm over the counter, half on the board."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import MU, loose

TOP, YAW, X, Y = .1211, 45.7, .3489, .2497               # the counter's height, direction from the stove's front to the wall, middle of its front edge
GRATE = .0473


def at(x, y, z=0.):
    """A place in the kitchen's axes."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [round(float(X+c*x-s*y), 4), round(float(Y+s*x+c*y), 4), round(TOP+z, 4)]


PAN = .1525, -.2825
scene = dict(
    title='Take the white lid off the pot and lay it on the stove', task='white_lid_onto_stove', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.022, full=True, points=.005))),
    objects=[
        dict(name='stove', model='steel_stove', at=at(0, 0), yaw=YAW),
        dict(name='kitchen', model='white_kitchen', at=at(0, 0), yaw=YAW),
        dict(name='lid', model='cutlery_white_lid', at=at(*PAN, GRATE+.1103), yaw=YAW+110.2, **loose('glaze', .45)),
        dict(name='pan', model='cutlery_white_pan', at=at(*PAN, GRATE), yaw=YAW+180, **loose('glaze', 1.7)),
        dict(name='casserole', model='casserole', at=at(.145, .270, GRATE), yaw=YAW, **loose('glaze', 3.4)),
        dict(name='cork', model='cork_trivet', at=at(.161, -.741, .0003)),
        dict(name='kettle', model='casserole_kettle', at=at(.485, -.735, .0003), yaw=YAW+180),
        dict(name='basket', model='casserole_basket', at=at(.35, -1.20, .0003), yaw=YAW+75),
        dict(name='board', model='veg_board', at=at(-.0549, -.4063, .0002), yaw=YAW),
        dict(name='spatula', model='casserole_spatula', at=at(-.037, -.391, .0066), yaw=YAW-8.8),
        dict(name='pans', model='pan_rack', at=at(.33, .70, .0003), yaw=YAW),
        dict(name='stand', model=('casserole_stand', dict(ground=round(TOP-.915, 4))), at=[0, 0, 0]),
    ],
    views=views('white_lid_onto_stove'),
)


def success(r):
    lid, pan, start = r.frame('lid')[1], r.frame('pan')[1], r.frame('lid', 0)[1]
    p = r.track('pan')
    grate = TOP+GRATE
    return dict(was_on=abs(start[2]-grate-.1103) < .004 and np.linalg.norm((start-r.frame('pan', 0)[1])[:2]) < .008, on_stove=abs(lid[2]-grate-.0040) < .0035 and r.tilt('lid') < 3, beside=np.linalg.norm((lid-pan)[:2]) > .20,
                pan_stands=r.tilt('pan') < 30 and np.linalg.norm(p[-1]-p[0]) < .06, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, put_down=r.falls('lid') < 1., still=r.speed('lid') < .03)
