"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-12/Tue_Dec_12_22%3A28%3A44_2023/recordings/MP4/23804457.mp4 | 6.9–9.07 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the red cube (a reddish orange in the video) on top of the blue cube. Recording: DROID WEIRD+5a211037+2023-12-12-22h-28m-44s (a person teleoperates a Franka, CC-BY 4.0).

Only 27.6 to 36.3 s of the recording. Before, the person takes a tower of four apart: the green cube onto the table, then the blue one with the orange one riding on it; there the orange one tumbles off at 26 s and
rolls to where this sim begins. Such a fall comes out differently every time, so that part cannot be repeated by a fixed path. After, the closed fingers only push the finished pair straight.
2.4 s of the sim the orange cube is taken from above, 7.6 s it is let go on the blue one. The green and the black cube stand beside them and must not be moved.
Measured: the cubes as in cube_tower_four (same cubes, six minutes earlier); their places from 50 corners in both room cameras at 28.2 s. The cameras had been moved since and their fit is worse here (corners
miss by 2 to 4 px, the hand by up to 6), so the places are only good to 5 mm; the hand takes and leaves the cube without touching another one.
Guessed: weights (650 kg/m3), room as in cube_tower_four. Tuned: nothing.
ready --physics: DOUBTFUL, start 26/32 with the orange cube off by 5 mm and 4 degrees; 32/32 and 31/32 with the hand off by 3 mm."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .0154                                              # the maple table
CUBES = dict(black=.065, green=.045, orange=.050, blue=.050)
LOOK = dict(black=(.105, .125, .15), green=(.06, .52, .40), orange=(.70, .19, .06), blue=(.12, .13, .29))
AT = dict(black=(.5209, -.1635, 87.8), green=(.5166, .0253, 84.0), orange=(.3922, -.0774, 57.7), blue=(.5880, -.0630, 10.3))


def cube(n):
    x, y, a = AT[n]
    return dict(name=f'{n}_cube', model=('painted_cube', dict(size=CUBES[n], rgb=LOOK[n], name=n)), at=[x, y, TOP+.0002], yaw=a, **loose('wood', round(650*CUBES[n]**3, 3)))


scene = dict(
    title='Put the red cube on top of the blue cube', task='orange_on_blue_cube', exposure=1.5,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.050, full=True, points=.005))),
    objects=[
        *[cube(n) for n in ('black', 'green', 'orange', 'blue')],
        dict(name='kitchen', model='maple_cabinet_kitchen', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(x1=.096, ground=TOP-.904)), at=[0, 0, 0]),
    ],
    views=views('orange_on_blue_cube'),
)


def middle(r, n, i=-1):
    turn, foot = r.frame(f'{n}_cube', i)
    return foot+turn[:, 2]*CUBES[n]/2


def on(r, a, b):
    """Cube a lies flat, on any of its sides, on cube b: its middle is above b, half of both cubes higher."""
    p, q = middle(r, a), middle(r, b)
    axes = r.frame(f'{b}_cube')[0]
    horizontal = np.abs(axes[2]) < .5
    inside = horizontal.sum() == 2 and np.abs((p-q) @ axes[:, horizontal]).max() < CUBES[b]/2
    return inside and abs(p[2]-q[2]-(CUBES[a]+CUBES[b])/2) < .004 and np.abs(r.frame(f'{a}_cube')[0][2]).max() > np.cos(np.radians(4))


def success(r):
    low = r.track('blue_cube')
    return dict(orange_on_blue=on(r, 'orange', 'blue'), foot_stays=np.linalg.norm(low[-1]-low[0]) < .06, others_stay=all(np.linalg.norm(r.track(f'{n}_cube')[-1]-r.track(f'{n}_cube')[0]) < .06 for n in ('black', 'green')),
                put_down=r.falls('orange_cube') < 1., still=max(r.speed(f'{n}_cube', last=.4) for n in CUBES) < .02, hand_clear=np.linalg.norm(r.points('orange_cube')-r.frame('hand')[1], axis=1).min() > .03)
