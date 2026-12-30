"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-30/Thu_Nov_30_16%3A30%3A12_2023/recordings/MP4/23804457.mp4 | 0–4.767 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the right lid of a coffee grinder.
Recording: DROID WEIRD+5a211037+2023-11-30-16h-30m-12s (a person teleoperates a Franka, CC-BY 4.0).
The arm takes the recorded joint angles.
The jaws close from above on the round black knob of the right lid (7.9 s) and lift it, sliding a little along the lid; at 12.7 s the hand sweeps to the left, the knob slips out of the
jaws and the lid is thrown over and leans just past upright against the knob of the other lid (13.4 s, here 13.2).
Then the hand moves away to the front.
Measured: the grinder's place, the size of its lids (222 x 245 mm for both) and the lid's angles from 23 clicks in both room cameras in one fit (2 px on average): 8 degrees at 9.2 s (12 here), 30 at 10.6 (33), 47 at 12.3 (55), 99 at the
end (99).
Knob: 38 mm wide, as the jaws' width says.
Pump pots, coffee machine, sink and cupboards from clicks in the same cameras.
Changed in the recording: the jaws are told 34 mm where DROID's command says 16.
The real gripper stopped at the knob and stayed there, 38 mm open, when the knob had slipped out; one told 16 mm would snap shut behind it and hold the lid.
It holds the knob with the jaws along the hinge, leads it round to 95 degrees while the knob turns between the pads, and lets go.
Guesses: the lid's weight (.35 kg, from its size in 1 mm steel) and with it the friction in the hinge, the shape of the knob's neck, all that the cameras do not see.
Everything but the lid is fixed.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

scene = dict(
    title='Open the lid of the coffee grinder that is next to the pump pots at least 80 degrees', task='grinder_lid_open', exposure=.6, start_over='path', real={'corner/lid': 98}, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.038, full=True, points=.005))),
    objects=[
        dict(name='corner', model='shoebox_coffee_corner', at=[.6182, .3005, .5176], yaw=-9.46, joints={'lid': hinge(.35, .111)}),
        dict(name='stand', model=('robot_stand', dict(ground=-.802)), at=[0, 0, 0]),
    ],
    views=views('grinder_lid_open'),
)


def success(r):
    q = r.angle('corner/lid')
    return dict(open=q > 80, still=abs(q-r.angle('corner/lid', -30)) < 1., hand_clear=np.linalg.norm(r.points('corner/lid')-r.frame('hand')[1], axis=1).min() > .05, open_deg=q)
