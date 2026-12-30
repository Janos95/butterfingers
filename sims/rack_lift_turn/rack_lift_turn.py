"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-08/Thu_Jun__8_15%3A41%3A27_2023/recordings/MP4/23404442.mp4 | 0–2.833 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift a cutlery rack by a divider and put it down turned and nearer. Recording: DROID IRIS+7dfa2da3+2023-06-08-15h-41m-27s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws come down with one finger on either side of an inner divider of the rack, just below its rim, pinch it (6.8 s), lift the rack 8 cm, turn it by 50 degrees and let go when it
stands on the table again (10.4 s). Table, room and cameras as in rack_slide (15h-38m-28s): the pictures of both room cameras lie on each other to the pixel.
The rack's length, width and height and its place at the start and in the end were fitted together to its outline in both room cameras (17 lines, .1 to 2 pixels); dividers, ledge, foot, dish and forks were clicked (0 to 6 mm).
It ends 8 mm and 1 degree from where it stands in the video. Guesses: the weight (.30 kg), the wall's thickness but for the divider (3 mm, what the jaws read), the room.
Not as in the video: the two forks and the soap dish in the rack are part of it; there they are loose and stay in it, the forks move a little. The fork on the table is loose.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP = -.1260
scene = dict(
    title='Lift the black cutlery rack by its inner divider, turn it by at least 25 degrees and put it down at least 10 cm closer to the arm', task='rack_lift_turn', exposure=1.1, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.003, full=True, points=.005))),
    objects=[
        dict(name='room', model='grey_lounge', at=[0, 0, 0]),
        dict(name='rack', model='cutlery_rack', at=[.6423, -.2436, TOP+.0002], yaw=246.9, **loose('plastic', .30)),
        dict(name='fork', model='white_fork', at=[.5010, -.0310, TOP+.0002], yaw=213.7, **loose('plastic', .006)),
        dict(name='stand', model=('candy_stand', dict(ground=-.565)), at=[0, 0, 0]),
    ],
    views=views('rack_lift_turn'), real={'rack': .076},
)


def success(r):
    (a, p), (b, q) = r.frame('rack', 0), r.frame('rack')
    turned = np.degrees(np.arctan2(b[1, 0], b[0, 0])-np.arctan2(a[1, 0], a[0, 0]))
    return dict(nearer=p[0]-q[0] > .10, turned=abs((turned+180) % 360-180) > 25, stands=settled(r, 'rack') and abs(r.points('rack')[:, 2].min()-TOP) < .006, put_down=r.falls('rack') < 1., still=r.speed('rack') < .02,
                let_go=np.linalg.norm(r.points('rack')-r.frame('hand')[1], axis=1).min() > .02, end_x_mm=1e3*q[0], end_y_mm=1e3*q[1], turned_deg=(turned+180) % 360-180)
