"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-06/Thu_Jul__6_16%3A30%3A47_2023/recordings/MP4/23404442.mp4 | 0–4.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the first stove knob from the left 45 degrees to the left and leave it so. Recording: DROID IRIS+938130c4+2023-07-06-16h-30m-47s (a person teleoperates a Franka, CC-BY 4.0) up to 16.4 s, where the knob is turned the farthest.

The hand comes from the counter, stands steeply over the knob (6 s), shuts its jaws on the ridge (10.4 s) and turns it to the left (from 12.2 s: the hand turns by 44 degrees). What follows is ours: the jaws open there to 60 mm
and the hand draws back 16 cm along its own fingers. In the video the knob is turned back.
The stove's panel comes from three frames of the moving wrist camera (caps, icons, lamp, display: 1 to 3 mm). Hand and camera do not agree on the height: the finger tips would have stood 4 to 10 mm above the ridge
that they hold, so the whole kitchen stands 9 mm higher than clicked.
Guesses: how stiff the knobs turn, that they need no pressing in, what the ridge looks like in detail, the kitchen away from the stove. All but the two left knobs is fixed.
The rule asks for 30 degrees to the left at the end; the video's farthest is 46.
Weak: with the hand off by 5 mm 27 of 32 pass (32 of 32 at 3 mm); the Franka ends at 35 degrees, since the knob slips in the jaws; the hand is partly hidden from outside (.54)."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import hinge
from tools.run import SIMS

scene = dict(
    title='Turn the first stove knob from the left counterclockwise by 30 to 80 degrees and leave it turned', task='stove_left_knob_on', exposure=.35, real={'stove/knob_left': 46.},
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0207, full=True, points=.005))),
    objects=[
        dict(name='stove', model='black_stove_kitchen', at=[0, 0, .009], joints={n: hinge(.04, .0275, 'stiff') for n in ('knob_left', 'knob_second')}),
        dict(name='stand', model=('black_low_stand', dict(ground=-.911)), at=[0, 0, 0]),
    ],
    views=views('stove_left_knob_on'), work=np.load(SIMS/'stove_left_knob_on/stove_left_knob_on.npz')['work'].tolist(),          # the hand's whole recorded way, also after 16.4 s
)


def success(r):
    q, o = (np.degrees(r.states[:, r.index(f'stove/{n}'), 13]) for n in ('knob_left', 'knob_second'))
    return dict(turned_left=30 < q[-1] < 80, still=abs(q[-30:]-q[-1]).max() < 1.5, other_knob_stays=abs(o).max() < 5,
                let_go=np.linalg.norm(r.points('stove/knob_left')-r.frame('hand')[1], axis=1).min() > .03, end_deg=q[-1])
