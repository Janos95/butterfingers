"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-12-12/Tue_Dec_12_17%3A32%3A19_2023/recordings/MP4/23404442.mp4 | 0.75–3.5 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the top one of three white kitchen drawers by its bar handle.
Recording: DROID IRIS+f94b8622+2023-12-12-17h-32m-19s, 3 to 14 s (a person teleoperates a Franka, CC-BY 4.0).
The hand comes slanting from above, closes round the flat bar (15 mm high by the jaws' width) and pulls the drawer 20 cm out.
The jaws' opening and the hand's way back after 11 s are ours: the recording ends with the bar in the hand.
All three drawers slide, so the text decides.
Unlike the video: there the hand slides 5 cm along the bar while it pulls, here the pads hold it, so the hand lags up to 54 mm behind its recorded place and the arm pushes sideways with 60 N.
The recorded hand's knuckle brushes the counter's edge.
Measured: fronts, gaps and bars in both room cameras (one fit of the place, checked with camera overlays).
Guesses: the drawers' weight (2.5 and 3 kg) and runners (engine/materials.py), that they are empty, their boxes behind
the fronts, all that is not near the drawers.
The rule: this drawer 14 cm open and at rest, the two others shut (2 cm)."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import slide
from tools.run import SIMS

AT, YAW = [.7500, -.1878, 0], -1.34                      # upper right corner of the top drawer's front, the way into the cabinets
DRAWERS = 'top', 'middle', 'bottom'
OBJECTS = [
    dict(name='kitchen', model=('office_kitchen', dict(moving=DRAWERS)), at=AT, yaw=YAW, joints=dict(top=slide(2.5), middle=slide(3.0), bottom=slide(3.0))),
    dict(name='stand', model=('black_low_stand', dict(ground=-.710)), at=[0, 0, 0]),
]


def at(X, D, z):
    """A place on the kitchen: X to the right along the fronts, D into them, z above the arm's base (m)."""
    c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
    return [round(float(v), 4) for v in (AT[0]+c*D+s*X, AT[1]+s*D-c*X, z)]


def scene_of(which):
    name = f'white_drawer_{which}'
    return dict(title=f'Open the {which} drawer of the three drawers beside the microwave at least 14 cm', task=name, exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0215, full=True, points=.005))),
                objects=OBJECTS, views=views(name), start_over='path start', real={f'kitchen/{which}': .20},
                work=np.load(SIMS/'white_drawer_top/white_drawer_top.npz')['work'].round(3).tolist(),         # both wait at the same place, seen by the same camera
                marks={f'{k} handle': [at(X, -.036, z) for X in (-.330, -.228, -.126)] for k, z in zip(DRAWERS, (-.058, -.225))})


def rule(r, this):
    q, k = r.angle(f'kitchen/{this}'), r.index(f'kitchen/{this}')
    return dict(open=q > .14, others_shut=max(r.angle(f'kitchen/{n}') for n in DRAWERS if n != this) < .02, still=abs(q-r.states[-20, k, 13]) < .01, open_m=q)


scene = scene_of('top')


def success(r):
    return rule(r, 'top')
