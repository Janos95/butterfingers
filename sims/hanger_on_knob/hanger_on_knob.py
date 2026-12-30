"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_13%3A50%3A37_2023/recordings/MP4/28451778.mp4 | 0–5.67 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take two white plastic coat hangers from a tiled counter and hang them on the knob of an upper cupboard door. Recording: DROID TRI+52ca9b6a+2023-10-24-13h-50m-37s (24 s, a person
teleoperates a Franka, CC-BY 4.0).

The hangers lie in one another. The jaws take both by one shoulder (5.6 s, 9 mm), lift them, turn them upright, bring the hooks over the knob and let go (17.3 s); both hang there.

The kitchen and hangers were measured in both room cameras. The cameras were fitted again (both room cameras within
2 cm of refit.json, held by the arm in 14 pictures) and the same places came out within 1 cm: the knob, its neighbour, crossings of the tiles, doors, corners and hooks of the hangers.
The counter is now at the measured -3 mm (range -2 to -5), down 9 mm from the old reconstruction. Kitchen, knob and both hangers move together.
The Franka follows a shorter path of our own through the recorded shoulder grip and the arc to the knob, at the corrected counter height. Guesses: weights (45 g each), a tube of 8.5 mm, the knob's neck (18.5 mm, as long as two hooks need), the thin web under the
hook, the rest of the kitchen. The wrist camera sits 2 cm nearer to the fingers than fitted, where it would look out of the hand's inside.
The two stacked hangers need more than 128 simultaneous contacts at lift. The current 176-contact engine keeps them all.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.03500, -.07027, .13300, -.00002, .98644, .16294, -.01954], 377.1, 0.   # the wrist camera, fitted with both room cameras
TOP = -.003
ROOM, YAW = np.array([.3665, -.0300, TOP]), np.radians(1.2)      # the kitchen
OUT = -np.array([np.cos(YAW), np.sin(YAW), 0])           # out of the cupboard door, along the knob's neck
KNOB = ROOM+[.268*np.cos(YAW)+.1159*np.sin(YAW), .268*np.sin(YAW)-.1159*np.cos(YAW), .5175]      # where the neck leaves the door

scene = dict(
    start_over='path first',
    title='Take the two white coat hangers from the counter and hang them on the knob of the cupboard door', task='hanger_on_knob', exposure=-.3,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0085, full=True))),
    objects=[
        dict(name='kitchen', model='rolltop_kitchen', at=[float(q) for q in ROOM], yaw=1.2),
        dict(name='hanger', model='white_hanger', at=[.4067, -.2364, TOP+.0089], yaw=-63., **loose('plastic', .045)),
        dict(name='under', model='white_hanger', at=[.4087, -.2314, TOP+.0002], yaw=-63., **loose('plastic', .045)),
        dict(name='things', model='rolltop_counter_things', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.8911)), at=[0, 0, 0]),
    ],
    views=views('hanger_on_knob'),
)


def in_hook(r, name):
    """Where the knob's neck goes through the hanger's plane: its place in the hanger (x, y), and how far from the door."""
    R, t = r.frame(name)
    p, d = R.T @ (KNOB-t), R.T @ OUT
    k = (.00425-p[2])/d[2] if abs(d[2]) > .2 else np.inf
    return (*(p+k*d)[:2], k) if np.isfinite(k) else (9., 9., 9.)


def success(r):
    out = {}
    for name in ('hanger', 'under'):
        x, y, k = in_hook(r, name)
        out |= {f'{name}_on_the_knob': bool(-.027 < x < .022 and .200 < y < .236 and 0 < k < .024), f'{name}_x_mm': 1e3*x, f'{name}_y_mm': 1e3*y, f'{name}_out_mm': 1e3*k}
    hand = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('hanger', 'under'))
    return dict(out, swing_gently=max(r.speed('hanger'), r.speed('under')) < .35, let_go=hand > .05, hand_mm=1e3*hand)
