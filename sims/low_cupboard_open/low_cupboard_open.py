"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-25/Thu_May_25_14%3A14%3A31_2023/recordings/MP4/23404442.mp4 | 0–3.233 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull a low cupboard door open by its round bar. Recording: DROID IRIS+7dfa2da3+2023-05-25-14h-14m-31s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the round bar of the shut door (8.3 to 8.6 s), pull the door 62 degrees round and let go (11.2 s); the door goes on a little by itself.
Both room cameras were fitted anew to the arm's outline. Counter, holes, splash, wall cabinets, open drawer and the things on the counter were clicked in both cameras (0.5 to 8 mm); the doors' front,
the bars (30.5 mm off the front) and the table's edge in several pictures of the moving wrist camera (0.1 to 1.5 mm). The hinge is a hidden one: it turns the door about a line 2 cm in front of it, found from
the hand's circle and from the door's free corner, shut and open. Guesses: the door's weight, what is inside of the cupboards but the grey bin, the row left of the drawer, the far half of the room, the notices' print.
Left out: cables, the camera stand behind the arm, the white bucket, door screws.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge

TOP = .036                                               # the counter's upper side, seen from the arm
scene = dict(
    title='Open the cupboard door under the counter that is next to the side wall at least 50 degrees', task='low_cupboard_open', arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0089, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='candy_office', at=[0, 0, TOP], joints={'door': hinge(3.9, .42)}),
        dict(name='things', model='office_things', at=[0, 0, TOP]),
        dict(name='stand', model='candy_stand', at=[0, 0, 0]),
    ],
    views=views('low_cupboard_open'), real={'kitchen/door': 70.5},
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(open=q > 50, still=r.speed('kitchen/door', last=.3) < .05, open_deg=q)
