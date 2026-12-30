"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-21/Tue_Nov_21_20%3A46%3A36_2023/recordings/MP4/23804457.mp4 | 0–6.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open a wall cupboard by its bow handle. Recording: DROID WEIRD+417ecf07+2023-11-21-20h-46m-36s, its first 25.4 s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the steel bow of the left one of the pair of doors above the stove (11.9 s), draw the door open and push it on to 93 degrees (94 in the video); the hand stays behind
the handle. Its right neighbour stands open all the time.
Cut off: afterwards the hand leaves past the handle. The real fingers give way there; the stiff ones of the sim hook on the bow and pull the door along. The rule therefore does not ask for a free hand.
Measured: the kitchen's place, the door's size and hinge and its angles from clicks in both room cameras in one fit. The wrist camera hangs upside down in this recording; ours does not.
The Franka's path is ours: along the recorded one its hand cuts 1.5 mm into the door. It takes the same bow from slightly above, turns half as far as the door and lets go at 90 degrees. It stands on a pedestal on the
floor in front of the counter, where one of the two recording cameras stood; that camera sees only the arm in its films.
Guesses: the door's weight (4.1 kg, from its size in board) and with it the friction in its hinges, what is behind the shut doors, all that the cameras do not see. Everything but the door is fixed.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Open the right one of the two closed cupboard doors at least 70 degrees', task='stove_cupboard_open', exposure=.8, start_over='path', real={'kitchen/door': 94},
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.010, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='shoebox_black_kitchen', at=[.579, .0055, -.121], yaw=2.74, joints={'door': hinge(4.1, .386)}),
        dict(name='stand', model=('robot_stand', dict(ground=-1.036)), at=[0, 0, 0]),
    ],
    views=views('stove_cupboard_open'),
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 70, still=abs(q-r.angle('kitchen/door', -30)) < 1., open_deg=q)
