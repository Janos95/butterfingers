"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-09/Tue_Jan__9_16%3A03%3A06_2024/recordings/MP4/20252535.mp4 | 0–3.35 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the black mug from the table on top of the microwave. Recording: DROID TRI+52ca9b6a+2024-01-09-16h-03m-06s (14.0 s).
0.0  the hand hangs over the cart: black mug, tin can and a checked towel in front, a white microwave behind them, a spice jar on top of it
4.4  comes down over the mug's rim, one finger inside the mug, and closes on its wall
5.5  lifts the mug and carries it back and up, over the microwave's front edge
9.5  lowers it onto the microwave's top, left of the jar; opens at 11.7; the mug stands, the hand goes up
Measured: places from clicks in both room cameras (they agree within 4 px), the mug's rim and handle, the microwave's corners and the cart's outline laid over the video. The fit of camera 2 started from its place in the recording
16h-52m-23s of the same afternoon; both cameras miss the hand by 1.4 px. The jaws hold the wall at 8.5 mm by their own reading, at 5 mm here: a Robotiq reads up to 3.5 mm too wide.
The mug's outline in both room cameras (41 points, .8 px on average): 102 mm across, 109 mm high; it was 104 and 112 before.
Guessed: weights (mug .42 kg), the microwave's door (shut, the task does not touch it), the back of the towel, the kitchen behind the window's light. The microwave stands still.
The package names the recording 16h-52m-23s: there the hand holds the handle so deep that a Franka's palm would stand in the mug's rim. It is the second recording here."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge, loose
from engine.success import settled

TABLE = -.026
WIDTH, DEPTH, HIGH = .513, .348, .312                      # the microwave

scene = dict(
    title='Put the black mug on top of the microwave', task='mug_on_microwave', exposure=.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0085, full=True))),
    objects=[
        dict(name='mug', model=('barrel_mug', dict(height=.109, broad=.981)), at=[.5717, -.1807, TABLE+.0002], yaw=42, **loose('glaze', .42)),
        dict(name='jar', model=('spice_jar', dict(dark=True)), at=[.8004, .1318, TABLE+HIGH+.0004], yaw=-60, **loose('glass', .19)),
        dict(name='microwave', model=('microwave_mugs', dict(width=WIDTH, depth=DEPTH, height=HIGH, open=0., proud=.030)), at=[.607, .4831, TABLE+.0002], yaw=-76.6, joints={'door': hinge(1.8, .424, 'stiff')}),
        dict(name='can', model='tall_can', at=[.806, -.242, TABLE+.0002], yaw=-20, **loose('metal', .03)),
        dict(name='towel', model=('check_towel', dict(outline=((.275, -.250), (.330, -.212), (.392, -.197), (.455, -.204), (.497, -.234), (.528, -.268), (.560, -.292), (.575, -.345), (.568, -.405), (.51, -.430), (.42, -.425), (.31, -.375)), mid=(.42, -.315), h=.050)), at=[0, 0, TABLE+.0002]),
        dict(name='table', model='microwave_table', at=[-.174, .075, TABLE], yaw=-2.9),
        dict(name='stand', model=('robot_stand', dict(ground=-.76)), at=[0, 0, 0]),
        dict(name='room', model='house_room', at=[-.165, .04, 0]),
    ],
    views=views('mug_on_microwave'),
)


def success(r):
    m, c, j = r.points('mug', 'microwave'), r.track('can'), r.track('jar')
    lo, hi = m.min(0), m.max(0)
    return dict(on_top_of_microwave=-.003 < lo[2]-HIGH < .004 and lo[0] > -.01 and hi[0] < WIDTH+.01 and lo[1] > -.04 and hi[1] < DEPTH+.01, rests=settled(r, 'mug'),
                released=np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min() > .04, put_down=r.falls('mug') < 1., still=r.speed('mug') < .02, can_stays=np.linalg.norm(c[-1]-c[0]) < .06, jar_stays=np.linalg.norm(j[-1]-j[0]) < .06 and r.tilt('jar') < 30,
                mug_travel_mm=1e3*np.linalg.norm(r.track('mug')[-1]-r.track('mug')[0]))
