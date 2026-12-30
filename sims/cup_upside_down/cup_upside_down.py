"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-13/Mon_Nov_13_14%3A13%3A24_2023/recordings/MP4/20252535.mp4 | 0–1.15 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A paper cup (two, one in the other) lies on its side on the white counter beside a carousel of coffee pods; the hand takes it round its foot from the side, turns it by a quarter and stands it upside down on its rim.

Rebuilt from DROID TRI+52ca9b6a+2023-11-13-14h-13m-24s (CC-BY 4.0): 4.6 s the jaws are closed round the foot, 5 to 8.8 s lift and turn. At 8.9 s it is let go in the air, still
leaning by about 30 degrees and 3 cm over the counter (its shadow shows the gap), drops onto its rim and stands. Ours does the same and comes to rest 2 cm from the place in the video; it rocks a little longer, so 1.5 s are added.
Cameras: the wrist camera from the printed board that leans on the counter (corners found in 48 frames, .5 px where the hand is slow; squares of 20 mm as printed on it), so its lens is this recording's own. Both room cameras as fitted to
the arm (droid fix: FINE); board and counter then agree in all three to 1 to 3 px. In one fit with them: the cup's two rims lying and standing, seven pictures, 1 to 2 px (once 4); the counter's height and slope (1.2 degrees, .0203 along x).
Cup: 88 mm at the rim, 59 mm at the foot, 122 mm high as a pair; lying it touches the counter with foot and rim, as the fit says to 2 mm.
Path: recorded, no option needed (the jaws in the wrist picture agree with their reading to 1 mm).
Guessed: weight (22 g for the pair), the cup's print, the machine, bin and hatch behind. Left out: the black spoon and the stack of cups at the far left.
Steady 27 of 32 (hand) and 22 of 32 (Franka) at 3 mm: a dropped cup now and then falls over.
`ready --physics` DOUBTFUL: start 22/32 with the cup off by 5 mm and 4 deg; friction x0.7: 2/8."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0328, -.0678, .1245, -.00337, .98331, .18171, -.00813], 361.9, 0.
TOP = .0728                                              # the counter
FOOT, ALONG = (.5289, -.3572), 9.6                       # middle of the cup's foot, and where it points
RIM, FOOT_R, HIGH = .0442, .0294, .1225


def lying(roll=115.):
    a, e, t = np.radians(ALONG), np.arctan2(RIM-FOOT_R, HIGH-.0015), np.radians(roll)
    z = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
    x = np.array([-np.sin(e)*np.cos(a), -np.sin(e)*np.sin(a), np.cos(e)])      # up
    y = np.cross(z, x)
    m = np.stack([x, y, z], 1)@np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    return dict(at=[*FOOT, float(TOP+FOOT_R*np.cos(e)+.0003)], quat=[float(q) for q in mat_quat(m)])


BOARD = np.array([[.7741, -.5782, .1334], [.6576, -.8328, .1346], [.5016, -.7617, .0797]])


def board():
    x, y = (BOARD[0]-BOARD[1])/.28, (BOARD[2]-BOARD[1])/.18
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    return dict(at=[float(v) for v in BOARD[1]+[0, 0, .0025]], quat=[float(q) for q in mat_quat(np.stack([x, np.cross(z, x), z], 1))])


scene = dict(
    title='Stand the paper cup upside down on the counter', task='cup_upside_down', exposure=.24,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0590, full=True, points=.005))),
    objects=[
        dict(name='cup', model='nested_paper_cups', **lying(), **loose('paper', .022)),
        dict(name='counter', model='window_counter', at=[.3583, 0, TOP], yaw=-.85),
        dict(name='carousel', model='pod_carousel', at=[.7030, -.4320, TOP+.0002]),
        dict(name='dispenser', model='pod_dispenser', at=[.6615, -.2460, TOP+.0002], yaw=-20.3),
        dict(name='machine', model='pod_coffee_machine', at=[.7010, .0310, TOP+.0002], yaw=-16),
        dict(name='board', model='charuco_board', **board()),
        dict(name='things', model='pod_counter_things', at=[0, 0, TOP+.0002]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('cup_upside_down'),
    then=dict(seconds=1.5, move=(0, 0, 0)),
)


def success(r):
    p = r.points('cup')
    return dict(upside_down=r.tilt('cup') > 168, on_the_counter=-.003 < p[:, 2].min()-TOP < .003, put_down=r.falls('cup') < 1., still=r.speed('cup') < .03,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, tilt_deg=float(r.tilt('cup')), cup_x=1e3*p.mean(0)[0], cup_y=1e3*p.mean(0)[1])
