"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-25/Wed_Oct_25_09%3A59%3A30_2023/recordings/MP4/20252535.mp4 | 0–3.02 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push a small clock radio along a glossy table with shut jaws, in two goes. Recording: DROID TRI+52ca9b6a+2023-10-25-09h-59m-30s (12.8 s).

The jaws shut in the air. The fingertips push the radio's rounded side 7 cm (5.5 to 6.5 s), slip up over its edge, hover, come back behind it and push it 9 cm further (9.8 to 11.1 s). It turns by 14 degrees.
Measured: the radio's outline in two wrist pictures (1 to 3 mm); its place at the start, after the first push and at the end from its badge and display in a room camera (.8 mm) and from when the fingertips meet it;
its height in the room camera; the table's plane from its front edge in both room cameras and the foot of the aluminium frame (it slopes by .040, -.013: levelled); the things on the table from both room cameras.
The wrist camera sits 6 mm lower in its picture than the calibration says (its own fingertips show it, and so do the crossings with the room cameras): taken into account.
In the sim the radio ends 1.7 cm from its place in the last picture. Guessed: its weight (.45 kg), all physics values, the room behind the table. Left out: the radio's cord and wire aerial (they lie slack in the
video), the second camera stand, the robot's own cable."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, FLOOR = -.0285, -.7705
CORNER, TURN = (.1393, -.0106), -44.5                    # the table's corner near the arm, the way of its front edge
AT, YAW = (.5455, -.0370), -20.9                         # middle of the radio's front edge, at the start
GOAL, GOAL_YAW = (.3855, -.0116), -34.7                  # and in the last picture

scene = dict(
    title='Push the clock radio at least 11 cm along the table towards the robot', task='clock_radio_push', exposure=-.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0008, full=True, points=.005))),
    objects=[
        dict(name='room', model='radio_dining_room', at=[*CORNER, TOP], yaw=TURN),
        dict(name='table', model='brown_dining_table', at=[*CORNER, TOP], yaw=TURN),
        dict(name='radio', model='clock_radio', at=[*AT, TOP+.0002], yaw=YAW, **loose('plastic', .45)),
        dict(name='things', model='dining_things', at=[*CORNER, TOP], yaw=TURN),
        dict(name='stand', model=('robot_stand', dict(ground=FLOOR)), at=[0, 0, 0]),
    ],
    real={'radio': 0.},                                      # it slides
    views=views('clock_radio_push'),
)


def success(r):
    m, at = r.frame('radio')
    way = np.array(GOAL)-AT
    along = float((at[:2]-r.frame('radio', 0)[1][:2]) @ way/np.linalg.norm(way))
    return dict(moved=along > .11, stands=r.tilt('radio') < 3 and abs(at[2]-TOP) < .004, still=r.speed('radio') < .02, hand_clear=np.linalg.norm(r.points('radio')-r.frame('hand')[1], axis=1).min() > .05,
                along_cm=100*along, off_cm=100*float(np.linalg.norm(at[:2]-GOAL)))
