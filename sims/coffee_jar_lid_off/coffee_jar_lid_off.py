"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-15/Wed_Nov_15_15%3A02%3A29_2023/recordings/MP4/20252535.mp4 | 0–3.48 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the steel lid off the slanted jar of coffee beans and lay it on the counter. Recording: DROID TRI+52ca9b6a+2023-11-15-15h-02m-29s (14.7 s; a person teleoperates a Franka, CC-BY 4.0).

0.0  white kitchen counter under a tiled wall: the jar beside a wooden coffee rack, its mouth leans 45 degrees towards the arm, the lid lies in it; bowl of beads, paper cup, sink
5.0  the hand comes in as steep as the lid leans, closes on the lid's button at 6.2
7.0  draws the lid off along the mouth's axis, turns it level over the counter
11.0 sets it down between cup and sink, opens at 12.8, goes up. The jar stays.
Measured: mouth and lid as leaning circles in both room cameras (0 to 2 px), before and after, the leaning also by the hand (46 degrees at the grip); counter by the sink's corner, the rack's foot and the lying lid: it slopes 2 degrees in the arm's frame
(levelled by `path ... .008,.035`); tiles, sink, rack, bowl, cup, bin by clicks. The lid ends at (.751, -.184), in the video at (.748, -.184). The jaws hold the button 8 mm off the pads' middle, as in the wrist's picture.
Guessed: weights (lid 160 g, jar with beans 1.5 kg), the plug under the lid and its play in the mouth (2.5 mm), the jar's back, coffee machine, cupboards and floor. The jar is drawn solid, its glass shows the beans' colour."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose

TOP, TILT, SEAT = .1020, 45., .1511                       # the counter; the jar's mouth: how far it leans, how high its middle lies over the counter
MOUTH, YAW = np.array([.9007, -.0721]), -12.              # where, and the jar's way round
COUNTER, TURN = np.array([.937, -.425]), -15.             # the counter's own frame (models/bean_jar.py)


def lean():
    a, b = np.radians(YAW), np.radians(-TILT)
    z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return z @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])


R = lean()
LID = np.array([*MOUTH, TOP+SEAT])+R @ [-.0021, 0, .0002]  # its plug lies against the lower side of the neck

scene = dict(
    title='Take the steel lid off the jar of coffee beans and lay it flat on the counter', task='coffee_jar_lid_off', exposure=.4,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0436, full=True, points=.005))),
    objects=[
        dict(name='lid', model='bean_jar_lid', at=LID.tolist(), quat=mat_quat(R).tolist(), **loose('metal', .16)),
        dict(name='jar', model=('bean_jar', dict(tilt=TILT, seat=SEAT)), at=[*MOUTH, TOP+.0002], yaw=YAW, **loose('glass', 1.5)),
        dict(name='bowl', model=('lounge_bowl', dict(rgb=(.05, .50, .75))), at=[.783, .145, TOP+.0002]),
        dict(name='cup', model=('lounge_paper_cup', dict(r=(.0285, .0445), height=.112)), at=[.718, -.030, TOP+.0002], yaw=60),
        dict(name='things', model='bean_counter_things', at=[*COUNTER, TOP], yaw=TURN),
        dict(name='kitchen', model='bean_kitchen', at=[*COUNTER, TOP], yaw=TURN),
        dict(name='stand', model=('robot_stand', dict(ground=-.797)), at=[0, 0, 0], quat=mat_quat(base('coffee_jar_lid_off')[0]).tolist()),
    ],
    views=views('coffee_jar_lid_off'),
)


def success(r):
    p, j, h = r.points('lid'), r.track('jar'), r.track('lid')
    return dict(on_counter=-.003 < p[:, 2].min()-TOP < .004, flat=r.tilt('lid') < 5, beside_jar=np.linalg.norm(h[-1][:2]-j[-1][:2]) > .11, jar_stays=np.linalg.norm(j[-1]-j[0]) < .06 and r.tilt('jar') < 30, put_down=r.falls('lid') < 1., still=r.speed('lid') < .02,
                hand_off=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04, lid_moved_mm=1e3*np.linalg.norm(h[-1]-h[0]))
