"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-12-24/Sun_Dec_24_19%3A11%3A17_2023/recordings/MP4/23897859.mp4 | 0–3.93 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Carry the tape dispenser past the black mug and stand it in front of the mug, as the outside camera sees it. Recording: DROID ILIAD+sbd7d2c6+2023-12-24-19h-11m-17s (15.8 s, CC-BY 4.0).

8.4 s the jaws close round the wide part of the dispenser with the tape roll (56 mm), it is carried 32 cm past the mug and let go at 13.2 s, 15 cm from the middle of the mug.
Dispenser, mug and what lies round them: edges, rims and corners in both room cameras, 3 mm. The replay ends within 1 cm of the real dispenser.
Guesses: the dispenser weighs 300 g (sand in its foot, some of it), the mug 330 g; the roll does not turn; umbrella, trays, ribbons and bows do not move; the cloth is flat, its folds are left out.
The rule: the dispenser stands less than 25 cm from the mug, on the side away from the arm (within 50 degrees), and the mug was not pushed. Of the 32 cm it must have gone eight tenths.
After letting go the wider Franka hand comes down on the clear tray with the orange paper and stays 3 cm above its path; the dispenser stands by then."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.0530
HUB, YAW, MUG = (.4657, -.1680), -30.6, (.6297, -.1172)
scene = dict(
    title='Put the tape dispenser on the other side of the black mug, in front of it', task='dispenser_past_mug', exposure=.40, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.056, full=True, points=.005))),
    objects=[
        dict(name='room', model='cloth_room', at=[0, 0, TOP]),
        dict(name='dispenser', model='black_tape_dispenser', at=[*HUB, TOP+.0002], yaw=YAW, **loose('plastic', .30)),
        dict(name='mug', model='office_black_mug', at=[*MUG, TOP+.0002], yaw=-42., **loose('glaze', .33)),
        dict(name='things', model='gift_things', at=[0, 0, TOP]),
        dict(name='scissors', model=('scissors', dict(scale=1.35)), at=[.868, -.066, TOP+.0057], yaw=153.),
        dict(name='chair', model='office_chair', at=[1.52, .05, TOP-.7398], yaw=-75.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('dispenser_past_mug'),
)


def success(r):
    p = r.frame('dispenser')
    d, m = p[1]+p[0]@[.015, 0, 0], r.frame('mug')[1]      # the middle of the dispenser
    s = (d-m)[:2]
    way = np.linalg.norm(s)
    hand = np.linalg.norm(r.points('dispenser')-r.frame('hand')[1], axis=1).min()
    return dict(beside=way < .25, in_front=s[0] > .06 and abs(s[1]) < 1.2*s[0], stands=settled(r, 'dispenser') and abs(r.points('dispenser')[:, 2].min()-TOP) < .004,
                mug_stands=r.tilt('mug') < 30 and np.linalg.norm(r.track('mug')[-1, :2]-r.track('mug')[0, :2]) < .06,
                put_down=r.falls('dispenser') < 1.3, still=r.speed('dispenser') < .03, hand_clear=hand > .02,
                way_mm=1e3*way, front_mm=1e3*s[0], aside_mm=1e3*s[1], fall=r.falls('dispenser'), hand_mm=1e3*hand)
