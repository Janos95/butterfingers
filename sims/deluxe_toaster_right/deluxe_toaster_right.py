"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-01/Thu_Jun__1_15%3A12%3A08_2023/recordings/MP4/23404442.mp4 | 0–1.68 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the right one of a toaster's two levers down. Recording: DROID IRIS+7dfa2da3+2023-06-01-15h-12m-08s (7 s; a person teleoperates a Franka, CC-BY 4.0).

The hand comes from the left with nearly shut jaws, stands on the lever's flat knob at 3 s and pushes it 65 mm down until 5 s, then backs away. In the first wrist picture there are only floor and cupboard fronts, no toaster.
For the right lever the Franka has its own way: on the recorded one its palm sank 1.9 mm into the toaster.
Measured: levers, dials and corners of the toaster, the counter's edge, microwave and paper roll in both room cameras (their rays meet within 4 mm, most within 1 mm), checked with camera overlays.
Guesses: the friction that keeps the lever where it is left (in the real one a latch does that, and a spring pushes against the finger), the floor's height, what the cameras do not see.
The rule: this lever 55 of 67 mm down and at rest, the other one up (6 mm), the hand 3 cm away."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import slide
from tools.run import SIMS

TOASTER, YAW = np.array([.6983, -.1301, .0620]), -14.1   # middle of its front's foot on the counter; the way into it
LEVER = dict(slide(.05, 'wood'), friction=4.)           # as in toaster_lever
OBJECTS = [
    dict(name='kitchen', model=('steel_green_kitchen', dict(ground=-.822)), at=[.650, .595, .0617], yaw=-15.6),
    dict(name='toaster', model='deluxe_toaster', at=TOASTER.tolist(), yaw=YAW, joints=dict(lever_right=LEVER, lever_left=LEVER)),
    dict(name='stand', model=('black_low_stand', dict(ground=-.760)), at=[0, 0, 0]),
]


def at(x, y, z):
    """A place on the toaster: x into it, y to the left along its front, z above the counter (m)."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [round(float(v), 4) for v in TOASTER+[c*x-s*y, s*x+c*y, z]]


def scene_of(which):
    name = f'deluxe_toaster_{which}'
    return dict(title=f'Push the {which} lever of the toaster down', task=name, exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(full=True))), objects=OBJECTS, views=views(name), start_over='path start',
                real={f'toaster/lever_{which}': .065},
                work=np.load(SIMS/'deluxe_toaster_right/deluxe_toaster_right.npz')['work'].round(3).tolist(),         # both wait at the same place, seen by the same camera
                marks={f'{k} lever': [at(.004, y+d, .124) for d in (-.018, 0, .018)] for k, y in (('left', .0885), ('right', -.0885))})


def rule(r, this, other):
    q, o = (r.angle(f'toaster/lever_{n}') for n in (this, other))
    return dict(down=q > .055, other_up=o < .006, still=abs(q-r.states[-10, r.index(f'toaster/lever_{this}'), 13]) < .002, down_mm=1e3*q,
                let_go=np.linalg.norm(r.points(f'toaster/lever_{this}')-r.frame('hand')[1], axis=1).min() > .03)


scene = scene_of('right')


def success(r):
    return rule(r, 'right', 'left')
