"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_10%3A54%3A33_2023/recordings/MP4/28451778.mp4 | 0–3.98 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Set the blue measuring scoop with three white cubes between the fork and the knife. Recording: DROID TRI+52ca9b6a+2023-11-02-10h-54m-33s (16.0 s, CC-BY 4.0).

7.5 s the jaws pinch the wall of the scoop next to its handle (5 mm), carry it 31 cm and let go at 15.3 s between the handles of the fork and the knife.
Table's edges, colander, cutlery and scoop: corners, ends and rims in one room camera (the colander covers the view of the other) and in the hand camera from several places, 4 to 6 mm.
The replay ends 3 mm from the real scoop.
The scoop's handle sticks in a black block that is carried along.
Guesses: scoop, cubes and block are one piece (110 g together); fork 45 g, knife 70 g; letter tiles, yellow bag, mug, pan and plastic bag do not move.
The rule: the scoop stands between the middle lines of fork and knife, 2 to 12 cm from each and beside their length, not beyond their ends; neither of them was pushed."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, SCOOP, SCOOP_YAW = -.0440, (.7930, -.0980), 16.
KNIFE, KNIFE_YAW, FORK, FORK_YAW = (.4740, -.0390), -27.8, (.4205, -.0720), -60.5
scene = dict(
    title='Put the blue measuring scoop between the fork and the knife', task='scoop_between_cutlery', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0050, full=True, points=.005))),
    objects=[
        dict(name='room', model='maple_window_table', at=[0, 0, TOP], yaw=-45),
        dict(name='scoop', model='frog_scoop', at=[*SCOOP, TOP+.0002], yaw=SCOOP_YAW, **loose('plastic', .110)),
        dict(name='fork', model='flat_fork', at=[*FORK, TOP+.0002], yaw=FORK_YAW, **loose('metal', .045)),
        dict(name='knife', model='flat_knife', at=[*KNIFE, TOP+.0002], yaw=KNIFE_YAW, **loose('metal', .070)),
        dict(name='colander', model='white_colander', at=[.5870, .2410, TOP+.0002], yaw=20, **loose('plastic', .25)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('scoop_between_cutlery'),
)


def success(r):
    p = r.frame('scoop')[1]
    side = {}                                             # of the scoop's middle from each one's middle line, + is towards the other; and how far along it
    for n, w, length in (('fork', 1, .199), ('knife', -1, .250)):
        q, o = r.frame(n)
        d = q.T @ (p-o)
        side[n] = w*d[1], d[0]/length
    hand = np.linalg.norm(r.points('scoop')-r.frame('hand')[1], axis=1).min()
    return dict(between=side['fork'][0] > .02 and side['knife'][0] > .02, near_both=max(s[0] for s in side.values()) < .12 and all(-.1 < s[1] < .9 for s in side.values()),
                rests=settled(r, 'scoop') and abs(r.points('scoop')[:, 2].min()-TOP) < .008, others_there=all(np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in ('fork', 'knife')),
                put_down=r.falls('scoop') < 1.3, still=r.speed('scoop') < .03, hand_clear=hand > .02,
                fork_mm=1e3*side['fork'][0], knife_mm=1e3*side['knife'][0], fork_along=side['fork'][1], knife_along=side['knife'][1], fall=r.falls('scoop'), hand_mm=1e3*hand)
