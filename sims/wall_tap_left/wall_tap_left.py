"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-01/Wed_Nov__1_11%3A08%3A59_2023/recordings/MP4/20252535.mp4 | 0–3.6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

The left lever of an old chrome wall tap is pulled towards the arm, not the right one. Recording: DROID TRI+52ca9b6a+2023-11-01-11h-08m-59s (15.2 s, a person teleoperates a Franka, CC-BY 4.0).

The jaws open round the end of the lever from above (7.3 s), pull it round while they close on it (8.4 to 10.3 s) and let go. Measured in both room cameras, which fit within 1 px, and in the wrist
camera: the two valves, 204 mm apart, the spout, the lever's length and thickness, the sink, the tiles. The lever stands at 86.7 degrees before and at about 130 after (two pictures): 42 to 44 degrees; here it goes 43 to 45.
Weak: the recorded jaws are 22 mm apart, here 16.5. The lever is 13 to 16 mm thick where they hold it, and the wrist picture shows a gap between it and one pad, so it was held askew; DROID's numbers are up to 3.5 mm too wide.
Guessed: the friction in the valve. In the video water runs from 10 s on; there is none here. NOT in the recording: that the right lever turns too. It may never turn by 8 degrees or more.
Left and right are the same for the arm and for the outside camera.
Checks: replay and Franka PASS at .9 mm overlap or less, 32 of 32 with the hand 3 mm off, both hands; 31 of 32 at 5 mm. `ready --physics` DOUBTFUL only for the jaws' width.
Played: the path to the right lever and both levers one after the other fail here."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge
from tools.run import SIMS

SINK, SINK_YAW = (.7987, .0007, -.003), -4.2


def on_sink(x, y, z):
    a = np.radians(SINK_YAW)
    return [round(float(v), 4) for v in (SINK[0]+x*np.cos(a)-y*np.sin(a), SINK[1]+x*np.sin(a)+y*np.cos(a), SINK[2]+z)]


scene = dict(
    title='Turn on the tap: pull its left lever away from the wall', task='wall_tap_left', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.018, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model=('wall_tap_sink', dict(two=True)), at=[.7987, .0007, -.003], yaw=-4.2, joints={k: hinge(.12, .07, 'stiff') for k in ('lever', 'right_lever')}),
        dict(name='things', model='wall_sink_things', at=[.7987, .0007, -.003], yaw=-4.2),
        dict(name='stand', model=('robot_stand', dict(ground=-.72, x1=.18)), at=[0, 0, 0]),
    ],
    real={'kitchen/lever': 42.5},
    views=views('wall_tap_left'),
    marks={n: [on_sink(-.0867, y+k*d, .2515+.006) for d in (.012, .025, .038, .051, .064)] for n, y, k in (('left_lever', -.0055, 1), ('right_lever', -.2100, -1))},
    work=np.load(SIMS/'wall_tap_left/wall_tap_left.npz')['work'].round(3).tolist(),
)


def success(r):
    lever, other = 'kitchen/lever', 'kitchen/right_lever'
    q = r.angle(lever)
    most = max(abs(r.angle(other, i)-r.angle(other, 0)) for i in range(0, len(r.states), 5))
    return dict(open=q > 30, was_shut=r.angle(lever, 0) < 5, still=abs(q-r.angle(lever, -30)) < 1, hand_away=r.distance('hand', lever) > .06, degrees=q, other_stays=most < 8, other_deg=most)
