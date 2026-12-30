"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-11-27/Mon_Nov_27_18%3A16%3A50_2023/recordings/MP4/27432424.mp4 | 0–5.2 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the top drawer of a kitchen unit by its steel bar.
Recording: DROID IPRL+89b42cd2+2023-11-27-18h-16m-50s (a person teleoperates a Franka, CC-BY 4.0).
The top one of three drawers between stove and sink.
Sizes: 22 clicked points (handles, gaps between the fronts, counter corner, open drawer) in both room cameras of the recording before it (18h-11m-33s,
rms 1.0 px); in this one they come out within 2 px.
That earlier one was left out: there the Robotiq's fingers fold round the bar behind their pads, which rigid jaws cannot do.
The hand pulls the bar, lets go while the drawer moves at .17 m/s, and it rolls on: to 214 mm in the video, 245 here.
On its way out the hand brushes the front from inside and
pushes the drawer to its stop, at 320 mm in the video; the runner's stop is set there (.322).
Runners: materials.slide 'bearing', chosen by the video: after the release the drawer loses about .2 m/s per second (bearing .16, runner .74).
The path was written with `late`: the jaws hold until the measured width moves, .15 s after the command.
Without it the drawer stops at 162 mm.
Guesses: weight of the drawer (4 kg), all that stands behind and inside; the things in the drawer are fixed in it.
Tuned: nothing else.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path drawer_beside_stove_open; tools.retarget would overwrite it).
It takes the same bar from the front, the fingers level and the jaws askew by 30 degrees, and leads the drawer all the way to its stop
at 322 mm instead of letting it roll.
"""
import numpy as np

from models.scenes.robot_views import arm, base, views
from engine.materials import slide

R, _ = base('drawer_beside_stove_open')
UNIT, YAW = [float(x) for x in R @ [.8406, -.0088, .0092]], -37.74

scene = dict(
    title='Open the top drawer beside the stove at least 15 cm', task='drawer_beside_stove_open', exposure=0., arm=dict(arm(), hand=('robotiq_hand', dict(grip=.015, full=True))), real={'unit/drawer': .32},
    objects=[
        dict(name='unit', model='kitchen_drawers', at=UNIT, yaw=YAW, joints={'drawer': slide(4., 'bearing')}),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('drawer_beside_stove_open'),
)


def success(r):
    q = r.angle('unit/drawer')
    return dict(open=q > .15, still=abs(q-r.angle('unit/drawer', -min(30, len(r.states)))) < .002, was_shut=r.angle('unit/drawer', 0) < .005, open_mm=1e3*q)
