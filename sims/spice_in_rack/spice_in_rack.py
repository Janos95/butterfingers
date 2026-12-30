"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-10/Wed_Jan_10_14%3A58%3A25_2024/recordings/MP4/28451778.mp4 | 0–2.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the spice jar from the chest into the upper storey of the spice rack. Recording: DROID TRI+52ca9b6a+2024-01-10-14h-58m-25s (8.8 s).
0.0  the hand hangs over a pine chest: a jar of herbs stands on it, behind it a round wire rack of two storeys; in the upper one a gap between the jars
3.0  comes down over the jar and closes on its black cap at 4.6 s (45 mm)
5.0  lifts it 21 cm and carries it to the rack, over the guard ring
7.6  sets it down in the gap on the side of the arm, opens at 8.0 and goes up
Measured: chest, rack, jars, box, bag and bucket laid over both room cameras of the recording (within 4 px); the storey's height from how far the hand rises between grip and put-down (145 mm); the jar's size from both cameras and the jaws.
Guessed: weights (a jar .16 kg), what the lower jars hold, the back of the rack. The rack and the jars in it that the hand does not come near stand still, the two next to the gap are loose. The jars are glass: drawn solid, their content on
the outside. Left out: a clear measuring jug at the picture's edge."""
from math import cos, radians, sin

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW, CORNER = .0668, -40., (.7392, -.2559)            # the chest: height of its top, how it is turned, its front right corner
RACK, FLOOR, AT = (.5345, .3210), .1445, .074              # the rack's middle, its upper floor over the chest, how far from the middle its jars stand


def seat(a, lift=.0004):
    return [RACK[0]+AT*cos(radians(a)), RACK[1]+AT*sin(radians(a)), TOP+FLOOR+lift]


scene = dict(
    title='Put the spice jar from the chest into the gap in the upper level of the spice rack', task='spice_in_rack', exposure=-.6, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.045, full=True))),
    objects=[
        dict(name='jar', model='spice_jar', at=[.3800, .2095, TOP+.0002], yaw=-60, **loose('glass', .16)),
        dict(name='jar_right', model='spice_jar', at=seat(-60), yaw=-150, **loose('glass', .16)),
        dict(name='jar_left', model=('spice_jar', dict(dark=True)), at=seat(148), yaw=140, **loose('glass', .16)),
        dict(name='rack', model=('spice_rack', dict(jars=(37,), first=-15., bag=195, hoop=(-.004, -.0057, -136))), at=[*RACK, TOP+.0002]),
        dict(name='tea', model='tea_box', at=[.5270, .0660, TOP+.0002], yaw=-17),
        dict(name='bag', model='paper_bag', at=[.700, .162, TOP+.0002], yaw=-24),
        dict(name='bucket', model='waste_bucket', at=[.851, .105, TOP+.0002]),
        dict(name='cup_big', model=('measuring_scoop', dict(r=.041, height=.040, handle=.072)), at=[.385, .497, TOP+.0002], yaw=-15),
        dict(name='cup_red', model=('measuring_scoop', dict(r=.033, height=.032, handle=.050, fill=(.62, .08, .07))), at=[.3225, .452, TOP+.0002], yaw=-65),
        dict(name='cup_green', model=('measuring_scoop', dict(r=.0275, height=.030, handle=.057, fill=(.42, .52, .33))), at=[.257, .447, TOP+.0002], yaw=-97),
        dict(name='chest', model='pine_chest', at=[*CORNER, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.85)), at=[0, 0, 0]),
        dict(name='room', model='chest_room', at=[*CORNER, TOP], yaw=YAW),
    ],
    views=views('spice_in_rack'),
)


def success(r):
    j, t, n = r.points('jar'), r.track('jar'), [r.track(k) for k in ('jar_right', 'jar_left')]
    return dict(in_rack=np.linalg.norm(r.frame('jar')[1][:2]-RACK) < .095 and -.004 < j[:, 2].min()-TOP-FLOOR < .020, released=np.linalg.norm(j-r.frame('hand')[1], axis=1).min() > .02, put_down=r.falls('jar') < 1., still=r.speed('jar') < .03,
                others_stay=max(np.linalg.norm(k[-1]-k[0]) for k in n) < .06)
