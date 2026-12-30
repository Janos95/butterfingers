"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-18/Wed_Oct_18_14%3A23%3A38_2023/recordings/MP4/28451778.mp4 | 0–2.52 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Press button 2 on the tower fan. DROID TRI+52ca9b6a+2023-10-18-14h-23m-38s,
wrist camera 19553404, shows the second dark button staying down.
Fan and room were triangulated from both room cameras. Estimated fan mass
3.2 kg. The real fan leans farther under the press (about 26 mm).
The Franka tilts its closed fingers 18 degrees across the row and presses
straight into the panel with one fingertip to clear both neighbours. Guide friction (estimated .75 N) holds each button against
its spring after release, approximating the latch for a single press.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import NEW, loose

GROUND = -.750
FAN, YAW = (.5059, .4362), -38.                            # the fan's axis; its buttons run from the white one away from the arm
BUTTONS = ('zero', 'one', 'two', 'three')


scene = dict(
    title='Press button 2 on top of the tower fan, the middle of the three dark buttons in the row. Let go with it still down.', task='second_fan_button', exposure=1.1,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='fan', model=('tower_fan', dict(contrast=True)), at=[*FAN, GROUND+.0004], yaw=YAW, joints={k: dict(mass=.012, friction=.75, damping=.4, mu=NEW['plastic']) for k in BUTTONS}, **loose('plastic', 3.2)),
        dict(name='room', model='white_living_room', at=[0, 0, 0]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('second_fan_button'),
)


def success(r):
    """Button two pressed, and no other one at any time as deep, up to .8 mm (3 mm is all the way; a hard push gives a little more)."""
    q = -1e3*np.array([[r.angle('fan/'+k, i) for k in BUTTONS] for i in range(0, len(r.states), 2)])
    n = BUTTONS.index('two')
    deep, other = q[:, n].max(), np.delete(q, n, 1).max()
    return dict(pressed=deep > 1.8, only_this=other < min(deep, 3.)-.8, held_down=q[-1, n] > 1.8, let_go=r.released('fan/two', clearance=.03), stands=r.tilt('fan') < 3 and np.linalg.norm(r.frame('fan')[1]-r.frame('fan', 0)[1]) < .05, deepest_mm=deep, other_mm=other)
