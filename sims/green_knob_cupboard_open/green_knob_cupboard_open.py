"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_16%3A37%3A00_2023/recordings/MP4/20252535.mp4 | 0–3.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-11-01-16h-37m-00s, the first 13 s of 30.5 (CC-BY 4.0): a wall cupboard is pulled open by its green glass knob.
The second half of the video, an open tea carton put onto the lowest shelf, passed with the recorded hand (30 of 32), but the Franka's palm is 20 cm wide and would be in the board above.
Measured by rays from both room cameras: front, frame, shelves, hinge and knob of the cupboard, counter; carton and cup also in the hand's picture.
Room camera 1 is DOUBTFUL; its shelves and knob agree with ours to 2 pixels.
The knob is pulled for 60 degrees, then the door swings on by itself: to 80 degrees here, to 86 in the video.
Guesses: its weight (3.5 kg), the depth of the cupboard and what stands in it; that is fixed, but for the purple cup.
`ready`: with the hand off by 5 mm in every direction the fingers miss the knob in 10 of 32 plays.
start_over='path start': the open door stands where the hand would wait.
It takes the
same knob, the fingers level and turned 30 degrees towards the hinge, the jaws one above the other, leads the door 73 degrees round while the hand turns half as far, lets go and leaves; the door stays there.
The arm stands elsewhere, on a pedestal.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import MU, hinge, loose

AT, YAW = (.872, -.660, -.0065), -14.5
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z):
    """A place in the kitchen's own axes: x into the wall, y along it to the left, z above the arm's foot."""
    return [AT[0]+c*x-s*y, AT[1]+s*x+c*y, AT[2]+z]


COUNTER, SHELF = .0509, .420
scene = dict(
    title='Open the wall cupboard door with the green knob at least 65 degrees', task='green_knob_cupboard_open', exposure=.6, start_over='path start',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='tape_cupboard', at=at(0, 0, 0), yaw=YAW, joints={'door_right': hinge(3.5, .39)}),
        dict(name='tea', model='tape_tea_box', at=at(-.4109, .7814, COUNTER+.0002), yaw=5.5, **loose('paper', .18)),
        dict(name='cup', model='purple_cup', at=at(-.2125, .6060, SHELF+.0002), yaw=0., **loose('plastic', .035)),
        dict(name='stand', model=('robot_stand', dict(ground=-.72, x1=.18)), at=[0, 0, 0]),
    ],
    real={'kitchen/door_right': 86},                    # degrees, its lower corner in room camera 2
    views=views('green_knob_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/door_right')
    leaf, hand = r.points('kitchen/door_right'), r.frame('hand')[1]
    return dict(door_open=q > 65, was_shut=r.angle('kitchen/door_right', 0) < 5, still=abs(q-r.angle('kitchen/door_right', -min(30, len(r.states)))) < 1, box_stands=r.tilt('tea') < 30 and r.falls('tea') < .5,
                cup_stands=r.tilt('cup') < 30, hand_clear=np.linalg.norm(leaf-hand, axis=1).min() > .03, door_deg=q, hand_mm=1e3*np.linalg.norm(leaf-hand, axis=1).min())
