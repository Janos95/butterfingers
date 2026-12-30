"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-26/Fri_May_26_10%3A46%3A12_2023/recordings/MP4/23404442.mp4 | 0–3.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the cupboard door under a sink open by its square bar.
Recording: DROID IRIS+7dfa2da3+2023-05-26-10h-46m-12s (a person teleoperates a Franka, CC-BY 4.0).
The arm takes the recorded joint angles.
The jaws close on the square bar of the shut door (10.1 s), pull the door 57 degrees round and let go (13.7 s); the door goes on a little by itself.
Both room cameras were fitted anew to the arm's outline.
Counter, sink, tap, dish rack, both bars and the things on the counter were clicked in both cameras (0.1 to 8 mm).
The bars and the doors' front
were fitted once more together with the wrist camera's place on the hand in four pictures in which it stands still (4.6 px): 12.7 mm square bar, 29 mm off the front; the jaws read 15.8 mm because they take it 14 degrees askew.
The hinge is a hidden one at the door's right edge, found from the hand's circle.
The hand rises 2.5 cm while it pulls; the real pads slide up past the bar's upper foot, the sim's catch below it, so the hand stays 1 to 2 cm low
at the end of the pull (14 mm, 22 when it lets go).
Guesses: the door's weight, what is inside of the cupboard, the oven, dishwasher and drawers beside it, the wall cabinets, all of the room behind the arm.
Left out: the camera stands behind the arm, a box on the floor, small things at the counter's far end.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path sink_cupboard_open; tools.retarget would overwrite it).
It takes the same bar with the jaws askew, the fingers 60 degrees from
straight down and turned 30 degrees away from the hinge, leads the door 69 degrees round, turning with it, and lets go.
The arm stands lower and further back, on a pedestal.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge

PLACE = dict(at=[.4165, -.2957, .0665], yaw=-2.2)        # between the two doors under the sink, on their outside, at the height of the counter's top
scene = dict(
    title='Open the cupboard door under the sink that is next to the dishwasher at least 50 degrees', task='sink_cupboard_open', arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0158, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='candy_sink_kitchen', **PLACE, joints={'door': hinge(4.3, .44)}),
        dict(name='things', model='candy_sink_things', **PLACE),
        dict(name='stand', model='candy_stand', at=[0, 0, 0]),
    ],
    views=views('sink_cupboard_open'), real={'kitchen/door': 69.},
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 50, still=r.speed('kitchen/door', last=.3) < .05, open_deg=q)
