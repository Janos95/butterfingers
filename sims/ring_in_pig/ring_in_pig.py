"""Source: https://rh20t.github.io/ (dataset) | 0–36.996 s | Licence: CC BY-SA 4.0

Take the metal ring from the mat and put it through the slot in the back of the golden pig, so that it drops inside. A Flexiv arm with a Dahuan AG-95 gripper did it.

Recording: RH20T (Fang and others), task_0072_user_0010_scene_0003_cfg_0001, rated 9 of 9; scenes 1 to 5 of RH20T are CC BY-SA 4.0. World: the base of the recorded robot, x forward.

The ring lies flat and is gripped at its rim by fingers that point straight down (12.0 s), so it stays square to the fingers; to bring it on edge the hand leans over by 42 degrees behind the pig, and the ring
goes in edge first, slanted, across the hand (24 s). It is let go at 25.2 s with its edge in the slot.

What of the path is ours: the recorded finger tips are kept, but the whole path stands 1.6 mm further along x and .8 mm lower, because as recorded the pads reach the ring with their last edge and lose it when
the hand is .3 mm off (the recording is known to 4 mm); from 15 to 19 s on the hand moves over by (-2, 7, -6) mm and turns by 1.3 degrees, which brings the ring to the middle of the slot, and leans 10 degrees
further than recorded, so that the ring goes in 38 degrees from upright instead of 48. Times, jaws and letting go are the recorded ones.

Measured in the wrist picture, whose place on the hand is published (RH20T's configs.json), by one fit over 21 pictures, upright and leaning hands (points of the mat meet to .4 mm, points of the pig to
1 to 2 pixels): slot 34 x 6.4 mm (+-1.5, +-.6), its middle 119 mm above the mat; ring 28.4 mm (+-.8), hole 11, thickness 2 (+-.5, its edge can hardly be seen). So the play is 2.2 mm on either side of the
ring's flat faces and 3 mm at either end, no more needs to be known about the ring. Outline of the pig: two views, 2 to 3 pixels. Both outside cameras in `views` stand where the real ones stood.
Guesses: weights (pig 350 g), friction, the pig's wall (3 mm), its feet and under side, the red signs on its flanks, the far end of the mat, the room.
"""
import numpy as np

from engine.materials import loose

MAT = -.0170                                              # top of the mat in the recorded robot's frame
PIG, YAW = (.6554, .1402), -80.

scene = dict(
    title='Put the metal ring through the slot in the back of the golden pig, so that it drops inside', task='ring_in_pig', start_over='path first', exposure=.4, clearance=2.,
    objects=[
        dict(name='ring', model='piggy_ring', at=[.6440, -.1080, MAT+.0001], **loose('metal', .0084)),
        dict(name='pig', model='golden_piggy_bank', at=[*PIG, MAT+.0001], yaw=YAW, **loose('lacquer', .35)),
        dict(name='mat', model='wide_mat', at=[0, 0, MAT-.002]),
        dict(name='table', model='aluminium_table', at=[0, 0, MAT-.0021]),
        dict(name='papers', model='papers', at=[.750, .085, MAT-.0020], yaw=-7.),
        dict(name='room', model='piggy_room', at=[0, 0, MAT-.0021]),
    ],
    views=[dict(pose=[.7022, -.3571, .5525, .9352, .1585, -.0574, -.3114], fov_px=448, width=640), dict(pose=[.8232, -.0412, .1435, .5878, .5911, -.3693, -.4108], fov_px=436, width=640)],      # as the real ones stood
)


def success(r):
    p = r.points('ring', 'pig')                          # in the pig's frame: its ceiling at the slot is 115 mm high
    x, y, z = p.mean(0)
    wide = max(1e-9, 1-(x/.0655)**2)**.26*(1-.053*x/.0655)       # the body's outline, as in models/piggy_bank.py
    body = (y/.0622)**2+((z-.056+.0076*x/.0655)/(.064 if z > .056 else .050))**2 < wide**2
    return dict(inside=bool(body) and p[:, 2].max() < .112, pig_stands=r.tilt('pig') < 10, still=r.speed('ring') < .03, ring_high_mm=1e3*p[:, 2].max())
