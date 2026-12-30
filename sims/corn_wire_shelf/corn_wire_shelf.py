"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-11-29/Wed_Nov_29_14%3A28%3A57_2023/recordings/MP4/20521388.mp4 | 0–2.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lay a toy corn cob across an open wire shelf to beside a green toy lime. Recording: DROID RAIL+daf8a660+2023-11-29-14h-28m-57s (a person teleoperates a Franka, CC-BY 4.0).

The jaws take the cob near its end across its ribs, lift it, carry it 24 cm to the right, lay it down on the wires between the lime and a slice of fruit and open.
The Franka's path is ours, not the recorded one: the recorded grip is on the end of the cob that gets thinner, and flat pads slide off there. It
takes the cob nearer its middle with the hand leaned 41 degrees, draws it out along the fingers, lays it down turned about 80 degrees from the recorded direction (the rule asks for beside the lime and lying, not for a direction) and lets go 20 mm above the wires.
The recorded jaws stop at 30.8 mm there, ours at 35.1: the cob's end is perhaps 4 mm too thick.
Measured: the shelf's wires (one every 19.9 mm, height to 2 mm) by laying them over both room pictures at once, all along the shelf; the heights that fit the wires equally well (12 mm apart, a wire
is taken for its neighbour) differ in what the things on them would measure, and only one fits all of them. Cob, bowl, lime, slice, cloth cube and carton from outlines in both room cameras to about 1 px.
Guesses: weights, the fruit slice's thickness, the wires' thickness (4 mm), what lies on the lower shelf and behind it (roughly), the room.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

SHELF, YAW = (.7888, .0036, -.0838), 2.38               # its middle truss at one of its wires; upper side of the wires
Z = SHELF[2]
GOAL = .7145, -.2029                                    # middle of the cob at the end of the video, yaw 69
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0310, full=True, points=.005)))

scene = dict(
    title='Lay the yellow corn cob down on the wire shelf next to the green lime', task='corn_wire_shelf', exposure=.9, arm=HAND,
    objects=[
        dict(name='corn', model='corn_cob', at=[.6613, .0350, Z+.0002], yaw=-66.3, **loose('plastic', .035)),
        dict(name='lime', model='green_lime', at=[.8046, -.1716, Z+.0002], yaw=-13.5, **loose('plastic', .040)),
        dict(name='slice', model='fruit_slice', at=[.6843, -.1160, Z+.0002], yaw=-70, **loose('plastic', .015)),
        dict(name='bowl', model='peach_bowl', at=[.8159, -.0324, Z+.0002], yaw=14, **loose('plastic', .070)),
        dict(name='cube', model='soft_cube', at=[.7375, .1081, Z+.0002], yaw=25.2, **loose('cloth', .060)),
        dict(name='shelf', model='chrome_wire_shelf', at=[*SHELF], yaw=YAW),
        dict(name='carton', model='carton_open', at=[.6365, -.5108, Z+.0002], yaw=14.7),
        dict(name='stand', model='rail_stand', at=[0, 0, 0]),
        dict(name='room', model='hat_white_corner', at=[0, 0, 0]),
    ],
    views=views('corn_wire_shelf'),
)


def success(r):
    (m, q), g, p = r.frame('corn'), r.frame('lime')[1], r.points('corn')
    middle = p.mean(0)
    return dict(next_to_the_lime=np.hypot(*(middle-g)[:2]) < .125, on_the_shelf=abs(p[:, 2].min()-Z) < .008 and middle[2]-Z < .025, lies=abs(m[2, 0]) < .17, put_down=r.falls('corn') < 1.2, still=r.speed('corn') < .05,
                lime_in_place=np.linalg.norm((g-r.frame('lime', 0)[1])[:2]) < .06, let_go=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .02,
                goal_mm=1e3*np.hypot(middle[0]-GOAL[0], middle[1]-GOAL[1]))
