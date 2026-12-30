"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-11-20/Mon_Nov_20_11%3A42%3A45_2023/recordings/MP4/20521388.mp4 | 0–1.92 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the left one of the two black cupboard doors under the granite counter by its bar. Recording: DROID RAIL+d027f2ae+2023-11-20-11h-42m-45s (8 s; a person teleoperates a Franka, CC-BY 4.0).

The jaws close on the upright bar (4.4 s, 17 to 14 mm; the bar is 14.2 mm thick by them), pull the door 20 degrees open (until 6.6 s) and open while the hand sweeps on to the left, so that a finger takes the door along
(7.0 to 7.8 s); at the last picture it stands at 67 to 70 degrees and still moves.
The cupboard is that of lab_door_shut (six days earlier); its place comes from 15 points in both room pictures and the grip (nearly all within 9 px; the second room camera fits badly at the picture's edge) and was
then moved by 3.6 mm to where the replay ends as the video does (69 degrees; 23 of 37 places within 5 mm pass). Lean of the cart under .4 degrees, left out.
The Franka's path is ours (the drawer path; its palm does not fit where the recorded hand went): it grips the bar with the fingers 60 degrees from straight down, from the recorded
arm's place. Never run tools.retarget on it.
The right door is 17 mm wider than in the video (325 instead of 308 mm), so that the pair is alike.
Weak: with the hand off by 5 mm only 23 of 32 pass (32 of 32 at 3 mm); from outside the cart hides half of the opened door (.49), both bars are seen fully. The Franka leaves the door at 58 degrees, the rule asks for 55.
Guesses: the doors' weight (2.7 kg, chipboard), a plain hinge without a catch, the inside of the right half, the things on the counter."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0142, full=True, points=.005)))
OBJECTS = [
    dict(name='cupboard', model='lab_counter', at=[.7796, .3578, .0240], yaw=2.27, joints={'door': hinge(2.7, .325), 'door_right': hinge(2.7, .325)}),
    dict(name='stand', model=('rail_stand', dict(ground=-.6808)), at=[0, 0, 0]),
]
scene = dict(
    title='Open the left plain black cupboard door under the granite counter at least 55 degrees', task='lab_door_open_left', exposure=1., arm=HAND, objects=OBJECTS, real={'cupboard/door': 68.}, views=views('lab_door_open_left'),
    then=dict(seconds=1., move=(0, 0, 0)),
    work=[[.64, .02, .20], [.76, .03, -.10], [.55, .22, -.10], [.55, -.17, -.10]],                     # both halves of the pair wait at the same place, seen by the same camera
    marks={'left bar': [[.756, .066, -.17], [.756, .066, -.04]], 'right bar': [[.754, -.006, -.17], [.754, -.006, -.04]]},
)


def rule(r, this, other):
    q = r.angle(f'cupboard/{this}')
    return dict(open=q > 55, other_shut=np.abs(r.angle(f'cupboard/{other}')) < 5, still=abs(q-r.angle(f'cupboard/{this}', -20)) < 2, open_deg=q)


def success(r):
    return rule(r, 'door', 'door_right')
