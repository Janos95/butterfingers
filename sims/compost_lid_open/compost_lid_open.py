"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-08/Thu_Feb__8_15%3A36%3A53_2024/recordings/MP4/20252535.mp4 | 0–4.083 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the lid of the pail for kitchen waste. Recording: DROID TRI+52ca9b6a+2024-02-08-15h-36m-53s (a person teleoperates a Franka, CC-BY 4.0).

A white pail with a green lid on the counter by the window. The jaws stay wide open; the lower one goes under the tab at the front of the lid (7.5 s), lifts it, follows it round and pushes it upright (13 s); the hand leaves, the lid stays standing.
Both room cameras found anew (the recorded ones are 5 and 21 deg off): finger tips clicked, then the arm's outline; twelve things seen by both agree to 1 to 7 mm. The pail's sloping rim, foot, pins and knob measured in both (1 to 2 pixels), the hole in the lid shut and open: it turns by 89 deg to a rest.
Under the hand the plastic lid goes 4.5 deg (12.5 s) to 9 deg (13 s) past that rest and springs back when let go (its edges in both room cameras). Here it can go as far, but does not spring back: it may stay up to 9 deg further open than the real one.
NOT UNDER THE LIMIT: on the replay the lid's tab goes 1.05 mm into the jaw at 13.3 s (allowed 1 mm), where the hand pushes against the stop and the real lid bends; .66 mm with the Franka.
Its friction from the video of 15h-38m-23s, in which it falls shut: from 65 deg in .28 s. Guessed: weight of the lid (130 g). The pail is fast (in the recording it does not move), so is all else."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from models.scenes.narrow_counter import clear

NAME = 'compost_lid_open'
lean = base(NAME)[0]
turn = 180.3
kitchen = dict(at=[.355, .545, .1555], yaw=turn)

scene = dict(
    title='Open the green lid of the white pail at least 65 degrees', task=NAME, exposure=2.3, arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='pail', model=('compost', dict(gives=.155)), at=[.5564, .3429, .1555], yaw=6.96),
        dict(name='things', model='compost_things', **kitchen),
        dict(name='room', model='narrow_room', **kitchen),
        dict(name='stand', model=('robot_stand', dict(x0=-.42, x1=.150, half=.262, ground=round(-.893+.1555, 3))), at=[0, 0, 0], quat=mat_quat(lean).tolist()),
    ],
    real={'pail/lid': 98.},
    views=views(NAME),
)


def success(r):
    q = r.angle('pail/lid')
    return dict(open=q > 65, still=r.speed('pail/lid', last=.3) < .05, hand_clear=clear(r, 'pail/lid') > .05, turned_deg=q)
