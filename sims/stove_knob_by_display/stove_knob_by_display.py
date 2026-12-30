"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-22/Wed_Nov_22_22%3A49%3A40_2023/recordings/MP4/23804457.mp4 | 0–4.667 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Of three stove knobs that stand together the one next to the display is turned to the right, not the middle one. Recording: DROID WEIRD+d5edb57c+2023-11-22-22h-49m-40s (a person teleoperates a Franka, CC-BY 4.0).

The hand comes down over the knob and shuts to 57 mm (9.9 s), which already turns it a little to the right; it opens, comes again with nearly shut jaws, takes the knob's grip
bar (13.3 s) and turns it with the wrist (13.3 to 16.6 s), then lets go and rises.
Counter, stove and knobs were measured with both room cameras, whose places were fitted anew over three recordings, and with the wrist camera; the bar's direction before and
after was read in wrist frames: 57 degrees. Here it turns 70: the jaws' first shutting pushes it 15 degrees, in the video hardly, and it stays in the jaws to the end. The rule
wants 35 to 78, and the middle knob must not be turned by 5 degrees or more.
NOT as in the recording: the middle knob turns too, and stands at the beginning as the other one does (60 degrees to the left of upright; in the video it stands upright).
Guesses: what holds the knobs (a stiff hinge without a click), where they stop (75 degrees), the cupboards' depth to 5 mm. Not there: the print on the panel, the sticky notes,
kettle, dish rack, sponge cup and wooden spoon, the oven's paper sign, the room behind the arm. The stand under the arm is a table, in the video a cart.
Checks: replay and Franka PASS at .7 mm overlap or less, 32 of 32 with the hand 3 mm off, both hands; `ready --physics` PASS (30 of 32 at 5 mm). Pushing the knob's bar round with closed jaws also counts.
Played: the path to the other knob and both knobs one after the other fail here."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge
from tools.run import SIMS

YAW, O = -145., (1.036, .092, .070)                      # counter height below the front left corner of the stove's panel
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def at(x, y, z=0.):
    """x to the right along the kitchen's front, y to the wall, z above the counter."""
    return [O[0]+c*x-s*y, O[1]+s*x+c*y, O[2]+z]


def rim(x):
    """Points on the rim of the knob that stands x to the right on the panel (models/sponge_and_sink.py), to be seen from outside."""
    a = np.radians(16.1)                                 # the panel's slope
    ring = [(x+.021*np.cos(t), .0715+.021*np.sin(t)*np.cos(a)-.013*np.sin(a), .0637+.021*np.sin(t)*np.sin(a)+.013*np.cos(a)) for t in np.linspace(0, 2*np.pi, 9)]
    return [[round(float(v), 4) for v in at(*p)] for p in ring]


scene = dict(
    title='Of the three stove knobs that stand together, turn the one next to the display clockwise by 35 to 78 degrees', task='stove_knob_by_display', exposure=.45,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0171, full=True, points=.005))), real={'kitchen/knob': 57.},
    objects=[
        dict(name='kitchen', model=('sponge_stove_kitchen', dict(moves='knobs')), at=at(0, 0), yaw=YAW, joints={k: hinge(.06, .05, 'stiff') for k in ('knob', 'middle')}),
        dict(name='red_bowl', model=('round_bowl', dict(r=.095, height=.075, rgb=(.80, .10, .06), foot=.05, spout=False)), at=at(.38, .47, .0685)),
        dict(name='green_bowl', model='round_bowl', at=at(.09, .52, .0665), yaw=YAW+100),
        dict(name='stand', model=('robot_stand', dict(ground=-.8435)), at=[0, 0, 0]),
    ],
    views=views('stove_knob_by_display'), marks=dict(knob_by_display=rim(.571), middle_knob=rim(.641)),
    work=np.load(SIMS/'stove_knob_by_display/stove_knob_by_display.npz')['work'].round(3).tolist(),
)


def success(r):
    q, other = (r.angle(f'kitchen/{k}')-r.angle(f'kitchen/{k}', 0) for k in ('knob', 'middle'))
    return dict(turned_right=35 < q < 78, still=abs(r.angle('kitchen/knob')-r.angle('kitchen/knob', -min(30, len(r.states)))) < 1,
                hand_off=np.linalg.norm(r.points('kitchen/knob')-r.frame('hand')[1], axis=1).min() > .03, turned_deg=q, other_stays=abs(other) < 5, other_deg=other)
