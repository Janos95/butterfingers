"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-14/Fri_Jul_14_15%3A11%3A56_2023/recordings/MP4/23404442.mp4 | 0–3.283 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move the pot, held by the handle of its locked lid, to the empty burner of the stove. Recording: DROID IRIS+938130c4+2023-07-14-15h-11m-56s (a person teleoperates a Franka, CC-BY 4.0).

A blue pressure pot with an orange knob on each side stands on the back burner; its lid is locked on, so the whole pot hangs on the flat strap in the lid's middle. The jaws take the strap across (14 mm wide), lift the
pot, carry it round the bowl to the front and set it down on the only free burner.

Measured: stove, pot, bowl and the things around as in pot_knob_far, the same kitchen on the same day, laid over both room cameras again; the strap is turned by 12 degrees against the line of the knobs; its
width (14.2 mm) agrees with the recorded jaws (13.8). The pot lands 38 mm from the burner's middle with the recorded hand, 32 mm with the Franka; about 45 mm in the video.
The pot and its lid are one body here (the lid is locked), the two knobs turn. The Franka's hand is kept back by 18 mm along its fingers from 10.0 s on: at the put-down the strap slides up between the jaws, and the
Franka's fingers are shorter than the recorded ones: without it 1 of 32 passes.
Guesses: weights (pot 1.31 kg with lid, bowl .42 kg), friction.
Not as in the video: loose cutlery beside the bowl is left out; the hood hangs too low by some centimetres in the two knob sims of this kitchen and is raised by 9 cm here.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge, loose

UP, STOVE, YAW = .0185, (.2985, -.021), -2.
COIL = UP-.0094
START, GOAL = (.7130, -.2790), (.4757, .189)                # the goal: the middle of the front left coil


def local(*points):
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return tuple(((x-STOVE[0])*c+(y-STOVE[1])*s, -(x-STOVE[0])*s+(y-STOVE[1])*c) for x, y in points)


# the towel's heap as it lies in pot_knob_far, in the stove's own frame
TOWEL = ((.0164, .1064), (.0550, .1088), (.0917, .0736), (.1314, .0427), (.1693, .0097), (.2195, -.0095), (.2261, -.0561), (.1637, -.0800), (.1171, -.0714), (.0783, -.0112), (.0373, .0437))

scene = dict(
    title='Move the pot by the handle of its lid to the empty burner of the stove', task='pot_to_empty_burner', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))),
    objects=[
        dict(name='pot', model=('lock_pot', dict(bow_at=12.)), at=[*START, COIL+.0002], yaw=-87.2, **loose('metal', 1.31),
             joints={'knob_far': hinge(.03, .066, 'stiff'), 'knob_near': hinge(.03, .066, 'stiff')}),
        dict(name='bowl', model='deep_grey_bowl', at=[.634, .003, UP-.0190+.0002], **loose('glaze', .42)),
        dict(name='kitchen', model=('stove_side', dict(towel=TOWEL, mid=(.1335, -.0085), hood=.09)), at=[*STOVE, UP], yaw=YAW),
        dict(name='stand', model=('black_low_stand', dict(ground=UP-.838+.0002)), at=[0, 0, 0]),
    ],
    views=views('pot_to_empty_burner'), back=((10.0, 0), (10.6, .018)),
)


def success(r):
    c, b = r.track('pot'), r.track('bowl')
    away = np.linalg.norm(r.points('pot')-r.frame('hand')[1], axis=1).min()
    off = np.linalg.norm(c[-1][:2]-GOAL)
    return dict(on_burner=off < .065 and abs(c[-1][2]-c[0][2]) < .015, upright=r.tilt('pot') < 6, bowl_stays=np.linalg.norm(b[-1]-b[0]) < .06 and r.tilt('bowl') < 30, released=away > .03, put_down=r.falls('pot') < 1.3,
                still=r.speed('pot') < .03, off_mm=1e3*off)
