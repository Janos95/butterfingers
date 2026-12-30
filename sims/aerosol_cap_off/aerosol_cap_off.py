"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-05-30/Tue_May_30_01%3A25%3A38_2023/recordings/MP4/20103212.mp4 | 0–2.72 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the frosted cap off the tall spray can and put it down on the table. Recording: DROID CLVR+236539bc+2023-05-30-01h-25m-38s (11.2 s; a person teleoperates a Franka, CC-BY 4.0).

What happens: the jaws close from above on the cap, which sits a little askew on the can, draw it off upwards, carry it 16 cm to the arm's right and stand it on the black table with its open side down.
Measured: can and cap in both room cameras, the cap's lean and width (59 mm between the jaws) also in the wrist camera; the table's edges and the room by eye from the room cameras. The video of the sim lies on the real one.
Guessed: weights (can 300 g, cap 14 g), how tightly the cap sits: here it rests on the can's shoulder and does not clamp.
The recording ends as the cap touches down, so the hand waits one more second (`then`) until it is at rest.
Rule: the cap stands upright on the table, over 7 cm from the can, let go; the can still stands where it stood."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, CAN = -.0452, (.5694, .0227)
scene = dict(
    title='Take the cap off the spray can and put it on the table', task='aerosol_cap_off', exposure=1.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.059, full=True, points=.005))),
    objects=[
        dict(name='table', model='panini_black_table', at=[0, 0, TOP]),
        dict(name='can', model='tall_spray_can', at=[*CAN, TOP+.0002], yaw=150, **loose('metal', .30)),
        dict(name='cap', model='frosted_cap', at=[.5633, .0211, .1211], quat=[.0454, -.1655, -.0116, .9851], **loose('plastic', .014)),
        dict(name='stand', model=('frog_black_stand', dict(edge=.125)), at=[0, 0, 0]),
        dict(name='room', model='kaist_lab', at=[0, 0, 0]),
    ],
    views=views('aerosol_cap_off'), then=dict(seconds=1., move=(0, 0, 0)),
)


def success(r):
    c, k = r.frame('cap')[1], r.frame('can')[1]
    hand = np.linalg.norm(r.points('cap')-r.frame('hand')[1], axis=1).min()
    return dict(on_table=abs(r.points('cap')[:, 2].min()-TOP) < .004 and settled(r, 'cap'), off_the_can=np.linalg.norm((c-k)[:2]) > .07, can_stands=r.tilt('can') < 30 and np.linalg.norm(r.track('can')[-1, :2]-r.track('can')[0, :2]) < .06,
                put_down=r.falls('cap') < 1.3, still=max(r.speed(n) for n in ('cap', 'can')) < .03, hand_clear=hand > .02, fall=r.falls('cap'))
