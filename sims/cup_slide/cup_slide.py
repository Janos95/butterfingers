"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-03-02/Thu_Mar__2_22_08_30_2023/recordings/MP4/23404442.mp4 | 0–1.717 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Slide a party cup over a round table by its wall. Recording: DROID IRIS+ef107c48+2023-03-02-22h-08m-30s (a person teleoperates a Franka, CC-BY 4.0).

One finger goes into the cup, the other stays outside; they pinch its thin wall and drag it, a pen standing in it, 25 cm to the right (as the outside camera sees it). The real wall is soft and gives by about 1 cm in
the jaws; this one is stiff. Measured: the cup at the start and at the end (250 mm apart), the table's rim and what lies on it were clicked in both room cameras. Guesses: the weights
(cup 12 g, pen 8 g), the far side of the room."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.1445
CUP, GOAL = np.array([.6186, -.2068]), np.array([.6224, .0435])
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0016, full=True)))
scene = dict(
    title='Slide the teal cup with the pen in it at least 10 cm to the right over the white round table by its wall', task='cup_slide', exposure=.5, arm=HAND,
    objects=[
        dict(name='cup', model='teal_party_cup', at=[*CUP, TOP+.0002], **loose('plastic', .012)),
        dict(name='pen', model='dark_pen', at=[.6140, -.2099, -.0859], quat=[.46719, .15247, .82696, -.27317], **loose('plastic', .008)),
        dict(name='room', model='cup_cafe', at=[0, 0, 0]),
        dict(name='bag', model='laptop_bag', at=[1.045, .118, TOP+.0002], yaw=130),
        dict(name='packet', model='packet', at=[1.060, -.215, TOP+.0002], yaw=28),
        dict(name='tea', model='dark_tea_box', at=[.700, -.402, TOP+.0002], yaw=24),
        dict(name='stand', model=('casserole_stand', dict(ground=-.836)), at=[0, 0, 0]),
    ],
    then=dict(seconds=.5, move=(0, 0, 0)),
    views=views('cup_slide'),
)


def success(r):
    p, q = r.frame('cup', 0)[1], r.frame('cup')[1]
    inside = r.local(r.points('pen').mean(0), 'cup')
    return dict(there=q[1]-p[1] > .10 and abs(q[0]-p[0]) < q[1]-p[1], stands=r.tilt('cup') < 4 and abs(q[2]-TOP) < .006, pen_in_cup=np.hypot(*inside[:2]) < .045 and 0 < inside[2] < .12,
                still=r.speed('cup') < .02, let_go=np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min() > .02, goal_mm=1e3*np.hypot(*(q[:2]-GOAL)), slid_mm=1e3*np.hypot(*(q-p)[:2]))
