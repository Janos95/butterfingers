"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-17/Wed_May_17_09%3A34%3A23_2023/recordings/MP4/23404442.mp4 | 0–3.23 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the second wall cupboard door from the right by its bar. Recording: DROID IRIS+7dfa2da3+2023-05-17-09h-34m-23s (13.8 s; a person teleoperates a Franka, CC-BY 4.0).

The hand comes up from the counter, level and askew, takes the left bar of the pair (7.9 s, 9 mm), draws the door along its arc by 36 degrees (8.2 to 9.8 s) and lets go (10 s); the door swings on to about 45 degrees and
stands there. The hand then draws back past its inner side and touches nothing more.
Kitchen: that of blue_cup_beside_bowl (three minutes later, the arm turned by 16 degrees); its place from twelve clicks in both room cameras (bars within 5 px; tray corner and thermostat up to 25), then moved by 3 mm into the middle of the places where the replay passes (26 of 37 within 4 mm), and the hinge from the
arc of the hand (radius within 1 mm of the model's). A lean of the arm of up to 4 degrees, on which clicks and arc do not agree, left out. End angle from the door's lower corner in both room pictures (40 and 48).
Weak: with the hand off by 5 mm 26 of 32 pass (32 of 32 at 3 mm); the video's door ends 5 degrees farther.
Guesses: the doors' weight (5.5 kg, 43 x 100 cm of chipboard), a plain hinge without a catch, what is behind the doors."""
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge

TOP, YAW = -.032, -20.85
OBJECTS = [
    dict(name='kitchen', model='marble_cupboards', at=[.3354, -.3540, TOP], yaw=YAW, joints={n: hinge(5.5, .427) for n in ('door_left', 'door_right')}),
    dict(name='stand', model='candy_stand', at=[0, 0, 0]),
]
scene = dict(
    title='Open the second wall cupboard door from the right at least 33 degrees', task='marble_cupboard_left', exposure=0., real={'kitchen/door_left': 45.}, start_over='path start',
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0090, full=True, points=.005))), objects=OBJECTS, views=views('marble_cupboard_left'),
)


def rule(r, this, other):
    q = r.angle(f'kitchen/{this}')
    return dict(open=q > 33, other_shut=abs(r.angle(f'kitchen/{other}')) < 5, still=abs(q-r.angle(f'kitchen/{this}', -20)) < 1.5, open_deg=q)


def success(r):
    return rule(r, 'door_left', 'door_right')
