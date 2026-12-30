"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-14/Tue_Nov_14_16%3A32%3A13_2023/recordings/MP4/20252535.mp4 | 0–3.367 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the lid of a bin by its tab. Recording: DROID TRI+52ca9b6a+2023-11-14-16h-32m-13s (a person teleoperates a Franka, CC-BY 4.0).

A steel bin for coffee capsules stands on a counter between a coffee machine and a stand of paper cups. The jaws stay open all the time. One finger goes up along the bin's front, catches the tab that stands out
over it and lifts the lid. The first time the lid slips off and falls shut again (5.5 to 6.7 s), the second time (9.9 to 13 s) the finger lifts it, reaches under it and pushes it over; it stays open, leaning back.
The same happens here, both times.
Measured: the bin in 53 places on the outline of its lid and foot in both room cameras and two wrist pictures, one fit (2 to 5 mm); the chute in the counter by crossing rays (.5 to 5 mm), from it the counter's slope
(5.5 %, the arm leans by that); how far the lid opens (107 degrees), the coffee machine, the cups, the mug and the tongs to 1 or 2 cm. The tab stands out 5 mm over the front, from the place where the finger catches it (2 mm).
Guessed: the lid's weight (.16 kg) and its hinge (engine/materials.py: a plain one). Nothing was tuned.
Not as in the video: the real bin is loose and the finger pushes it back by 4 mm and then by about 1 cm; here it stands fast, since the engine has no loose things with a lid. It stands where it stood at the start.
Left out: the spoons in the mug, the bag on the paper cup, the bottle, what lies in the far part of the kitchen.
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import hinge, loose

LEAN = base('cup_bin_lid_up')[0]                   # measured in the arm's frame -> level world
BIN, YAW = LEAN @ [.6761, -.4818, .0165], 166.8
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """A place seen from the bin: x to its front, y along the counter, z above the counter."""
    return [BIN[0]+c*x-s*y, BIN[1]+s*x+c*y, BIN[2]+z]


scene = dict(
    title='Open the lid of the steel bin past the upright, at least 95 degrees', task='cup_bin_lid_up', exposure=1.2, arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='bin', model='cup_bin', at=at(0, 0, .0002), yaw=YAW, joints={'lid': hinge(.16, .120)}),
        dict(name='mug', model='white_red_mug', at=at(.190, -.229, .0003), yaw=YAW-140, **loose('glaze', .33)),
        dict(name='paper_cup', model='cup_nook_paper', at=at(.142, -.372, .0003), **loose('paper', .012)),
        dict(name='tongs', model='cup_tongs', at=at(.297, -.274, .0003), yaw=YAW-43, **loose('plastic', .11)),
        dict(name='nook', model='cup_nook', at=at(0, 0), yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=-.672)), at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('cup_bin_lid_up'), real={'bin/lid': 107.},
)


def success(r):
    q = r.angle('bin/lid')
    return dict(open=q > 95, still=abs(q-r.angle('bin/lid', -min(30, len(r.states)))) < 1, hand_clear=np.linalg.norm(r.points('bin/lid')-r.frame('hand')[1], axis=1).min() > .05, others_stand=all(r.tilt(n) < 30 for n in ('mug', 'paper_cup', 'tongs')), open_deg=q)
