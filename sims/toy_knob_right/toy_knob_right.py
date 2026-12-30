"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-12-15/Fri_Dec_15_10%3A24%3A26_2023/recordings/MP4/22008760.mp4 | 0–2.83 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Turn the right one of three stove knobs of a toy kitchen counterclockwise.
Recording: DROID AUTOLab+7cb094d5+2023-12-15-10h-24m-26s, its first 11.3 s (a person teleoperates a Franka, CC-BY 4.0).
The hand comes from the left with open jaws, stands them astride the knob's upright bar at 8 s, closes and turns by about 30 degrees at 10 to 11 s; the pads slip on the bar at the end.
The jaws' opening and the way back are ours.
toy_knob_middle is the same scene, start and outside camera with the path moved along the panel by 76 mm; only the text tells which knob.
The same for the left knob did not hold (18 of 32 with the hand 5 mm off).
The kitchen is that of three_doors (measured there), its place fitted in both room cameras, then in four wrist pictures by the rings of two knobs (4 mm).
Guesses: how hard the knobs turn (engine/materials.py, 'stiff'), pots and cups.
The rule: this knob more than 20 degrees to the left and at rest, the two others within 6 degrees, the hand 3 cm away."""
import numpy as np

from models.scenes.robot_views import arm, views
from models.toy_kitchen_views import LAB
from engine.materials import hinge
from tools.run import SIMS

AT, YAW = np.array([.6164, .1891, -.1951]), 6.18         # the corner of fridge, counter and doors on the table; the way into the kitchen. Fitted in both room cameras, then 4 mm left and 4 mm up: the rings of two knobs in four wrist pictures (1 px)
OLD = np.array([.6188, -.0745, -.0998]), -5.2            # the same in three_doors, half an hour later: table and room are measured there


def at(X, D, z=0.):
    """A place on the kitchen: X to the right along its front, D behind the doors' face, z above the table (m)."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [round(float(v), 4) for v in (AT[0]+c*D+s*X, AT[1]+s*D-c*X, AT[2]+z)]


def later(x, y, z):
    """A place of three_doors in this recording's frame: the arm's cart stood elsewhere, the kitchen on its table did not move in the room."""
    a = np.radians(YAW-OLD[1])
    d = np.array([x, y, z])-OLD[0]
    return [round(float(v), 4) for v in (AT[0]+np.cos(a)*d[0]-np.sin(a)*d[1], AT[1]+np.sin(a)*d[0]+np.cos(a)*d[1], AT[2]+d[2])]


KNOBS = dict(left='knob1', middle='knob2', right='knob3')
OBJECTS = [
    dict(name='room', model='toy_corner_room', at=later(0, 0, 0), yaw=YAW-OLD[1]),
    dict(name='stand', model=('robot_stand', dict(ground=-.8040)), at=[0, 0, 0]),
    dict(name='table', model=('round_white_table', dict(ground=-.649)), at=later(.895, -.306, OLD[0][2])),
    dict(name='kitchen', model=('round_toy_kitchen', dict(angles={'upper': 155., 'lower': 140.})), at=AT.tolist(), yaw=YAW, joints={k: hinge(.03, .0310, 'stiff') for k in KNOBS.values()}),
    dict(name='pan', model='toy_black_bowl', at=at(.098, .125, .4745)),
    dict(name='pot', model=('toy_cream_pot', dict(r=.063)), at=at(.315, .135, .4890), yaw=60),
    dict(name='pan_back', model=('toy_black_bowl', dict(r=.095, height=.070)), at=at(.492, .135, .4890)),
    dict(name='cup_a', model=('toy_tumbler', dict(r=.043, foot=.035)), at=at(-.190, .062, .6212)),
    dict(name='cup_b', model=('toy_tumbler', dict(rgb=(.72, .66, .05))), at=at(-.128, .110, .6212)),
    dict(name='cup_c', model=('toy_tumbler', dict(rgb=(.25, .68, .72))), at=at(-.060, .066, .6212)),
]


def scene_of(which):
    name = f'toy_knob_{which}'
    return dict(title=f'Turn the {which} stove knob of the toy kitchen counterclockwise by at least 20 degrees', task=name, exposure=0., arm=dict(arm(wrist=LAB), hand=('robotiq_hand', dict(grip=.037, full=True, points=.005))),
                objects=OBJECTS, views=views(name), start_over='path start', real={f'kitchen/{KNOBS[which]}': 32.},
                work=np.load(SIMS/'toy_knob_right/toy_knob_right.npz')['work'].round(3).tolist(),         # all three wait at the same place, seen by the same camera
                marks={f'{k} knob': [at(X-.02, -.01, .419), at(X+.02, -.01, .419), at(X, -.01, .400), at(X, -.01, .438)] for k, X in (('left', .294), ('middle', .370), ('right', .446))})


def rule(r, which):
    q = {k: -np.degrees(r.states[:, r.index(f'kitchen/{n}'), 13]) for k, n in KNOBS.items()}
    this = q.pop(which)
    return dict(turned_left=this[-1] > 20, still=abs(this[-20:]-this[-1]).max() < 1.5, others_stay=max(abs(o).max() for o in q.values()) < 6,
                let_go=np.linalg.norm(r.points(f'kitchen/{KNOBS[which]}')-r.frame('hand')[1], axis=1).min() > .03, end_deg=this[-1])


scene = scene_of('right')


def success(r):
    return rule(r, 'right')
