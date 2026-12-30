"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-13/Fri_Oct_13_10%3A58%3A44_2023/recordings/MP4/20521388.mp4 | 0–1.683 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Swing the tall cupboard door of a white toy kitchen open. Recording: DROID RAIL+daf8a660+2023-10-13-10h-58m-44s (a person teleoperates a Franka, CC-BY 4.0).

The door stands ajar. The open jaws come down over the cupboard's front edge, the right finger goes behind the door and swings it open; nothing is gripped.
Measured: the kitchen's place from 11 points in both room cameras (3 px on average) and from the two fingers, which pass 1 mm beside the cupboard's front edge and behind the door; it was moved by 6 and 8 mm for that.
The door's angles from its outline in the room cameras, sim against video: 16/13 at 4.1 s, 45/42 at 4.5 s, 72/72 at 5 s. At the start 9 degrees, which agrees with the gap in the wrist camera (the room cameras: 3 to 6).
In the video the door strikes the arm's table at 72 degrees and swings back to 52. Here the hinge ends at 72 and the door stays there: it does not swing back.
The arm's table was measured in both room cameras for this (front edge .340, ends at -.28 and .285): the door meets its edge at 72 degrees in the sim too.
The hinge is that of the same toy kitchen in lab recordings (models/toy_kitchen_views.py). Guessed: the door's weight, the milk carton's weight, the room behind, and what lies on the arm's table (left out).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from models.toy_kitchen_views import OPEN, door
from engine.materials import loose

KITCHEN, YAW = (.5904, .0546, -.7945), 6.54
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place on the kitchen: x into it from the face of its doors, y to the left of the tall cupboard's right side, z above the floor."""
    return [round(float(KITCHEN[0]+c*x-s*y), 4), round(float(KITCHEN[1]+s*x+c*y), 4), round(KITCHEN[2]+z, 4)]


scene = dict(
    title='Swing the tall cupboard door of the white toy kitchen wide open', task='toy_cupboard_open', exposure=.4, arm=dict(arm(), hand=(OPEN[0], dict(OPEN[1], points=.005))),
    objects=[
        dict(name='kitchen', model='milk_white_kitchen', at=at(0, 0), yaw=YAW, joints={'upper': door('upper', 9.)}),
        dict(name='milk', model='white_milk', at=at(.182, .042, .8494), yaw=YAW+20, **loose('paper', .03)),
        dict(name='ball', model='ball', at=at(.201, -.250, .4714)),
        dict(name='block', model='wooden_green_block', at=at(.216, -.437, .4714)),
        dict(name='stand', model=('rail_stand', dict(edge=.340, y0=-.28, y1=.285, clamps=(-.125, .110), ground=KITCHEN[2])), at=[0, 0, 0]),
        dict(name='room', model=('rail_lab', dict(ground=KITCHEN[2])), at=[0, 0, 0]),
    ],
    real={'kitchen/upper': 72.},
    views=views('toy_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/upper')
    return dict(open=q > 60, still=r.speed('kitchen/upper', last=.3) < .03, was_shut=r.angle('kitchen/upper', 0) < 15, open_deg=q, widest_deg=max(r.angle('kitchen/upper', i) for i in range(0, len(r.states), 5)))
