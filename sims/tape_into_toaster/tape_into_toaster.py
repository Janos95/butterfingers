"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_15%3A24%3A54_2023/recordings/MP4/20252535.mp4 | 0–6.6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-10-24-15h-24m-54s: a roll of blue tape goes into the toaster oven, whose glass door is then turned up and shut.

8.3 s: the jaws close round the wall of the roll, one finger in its hole; it is lifted, carried 45 cm and let go on the wire shelf at 15.3 s. 19.5 to 24.5 s: a finger goes under the open door from the side and lifts it
until it stands 20 degrees open; 25 to 27.5 s: the open hand comes from in front and presses the half-moon handle until the door is shut. (DROID, CC-BY 4.0.)
Measured in both room cameras (FINE): the oven's corners, opening, shelf, hinge and handle (0 to 2 mm), the roll (circle, 105 mm wide, 24 high, its hole 79 mm in the wrist picture), keyboard, table's edge, things on it (one ray
on the table, 5 mm). The oven slides about 3 cm back during insertion. Its measured end is (.583, .3887), so start it 30 mm forward along its depth axis.
The feet are rubber. Estimate 2 kg excluding the door from a .4 square metre steel shell, .5 mm thick, plus heaters and hardware.
Guesses: the door's weight (350 g); it stays where it is left, as in the video ('stiff'). Weight of the roll 120 g. The glass is drawn dark and solid. The things on the runner are simple shapes.
The Franka path takes the left side of the roll, sets it on the shelf and pushes it the rest of the way in.
It follows the recorded lift from the side, then presses up and back on the handle. The oven is free to slide
during both operations. The glass hides the roll once shut, so check its position in the oven frame.
The text path moves the oven about 9 cm overall, including 5 cm during the lift, more than in the recording.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose

TOP, YAW = -.0165, -23.2
OVEN = (.5712, .3611)

scene = dict(
    start_over='path first',
    title='Put the roll of blue tape into the toaster oven, then shut its glass door', task='tape_into_toaster', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.018, full=True, points=.005))),
    objects=[
        dict(name='room', model='dark_dining', at=[0, 0, TOP], yaw=YAW),
        dict(name='oven', model='play_white_oven', at=[*OVEN, TOP+.0002], yaw=YAW, **loose('rubber', 2.), joints={'door': hinge(.35, .168, 'stiff')}),
        dict(name='tape', model='blue_tape', at=[.560, -.1445, TOP+.0002], **loose('plastic', .12)),
        dict(name='keyboard', model=('keyboard', dict(size=(.487, .133))), at=[.4900, .4748, TOP+.0002], yaw=239.9),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('tape_into_toaster'), real={'oven/door': 90},          # lies flat open at first, shut at the end
)


def success(r):
    a = r.angle('oven/door')
    x, y, z = r.points('tape', 'oven').T
    hand = np.linalg.norm(r.points('tape')-r.frame('hand')[1], axis=1).min()
    inside = (x.min() > .020 and x.max() < .295 and y.min() > -.004 and y.max() < .190
              and z.min() > .040 and z.max() < .182)
    return dict(tape_in_oven=inside, put_down=r.falls('tape') < 1., released=hand > .03,
                oven_upright=r.tilt('oven') < 5, door_shut=a < 6., was_open=r.angle('oven/door', 0) > 80,
                still=r.speed('tape') < .03 and abs(r.speed('oven/door')) < .1, door_deg=a)
