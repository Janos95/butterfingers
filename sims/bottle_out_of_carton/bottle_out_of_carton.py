"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-10-22/Sun_Oct_22_13%3A45%3A36_2023/recordings/MP4/27432424.mp4 | 0–4.717 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the water bottle out of the deep box and stand it in the low brown box. Recording: DROID IPRL+5085c3ce+2023-10-22-13h-45m-36s (a person teleoperates a Franka, CC-BY 4.0).

The hand reaches into the open carton, takes an empty water bottle by its cap (34 mm), lifts it over the wall, carries it 65 cm across the counter and stands it in the carton's lid, which lies on its back
and holds three such bottles already. The whole path is replayed.
Measured: carton, lid and the bottles' feet in both room cameras and the wrist pictures; the outside cameras lie 13 mm nearer to the arm than the recorded hand, the places here are the hand's.
Guesses: weights (empty bottle 30 g). The things in the carton are a yellow book and a box of cards. Not there: the card with paper leaning on the carton's wall, the small things on the counter, cables."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.1620                                                    # the counter; the carton's and the lid's floors are 4 mm thick
CAP, HEIGHT = (.5668, -.0094), .1825
TRAY, YAW = np.array([.3570, .5290]), 76.
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))

scene = dict(
    title='Take the water bottle out of the deep box and stand it in the low brown box', task='bottle_out_of_carton', exposure=1.9,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='bottle', model='water_bottle_with_label', at=[*CAP, TOP+.0042], yaw=20., **loose('plastic', .03)),
        dict(name='carton', model='colander_carton', at=[.5310, .0680, TOP+.0001], yaw=65.8),
        dict(name='tray', model=('colander_carton', dict(length=.385, wide=.310, height=.045, holes=False)), at=[*map(float, TRAY), TOP+.0001], yaw=YAW),
        dict(name='flat_box', model='flat_carton', at=[.4250, .5270, TOP+.0043], yaw=YAW),
        dict(name='bottle_2', model='water_bottle_with_label', at=[.4025, .4782, TOP+.0043+.0318], yaw=100., **loose('plastic', .03)),
        dict(name='bottle_3', model='water_bottle_with_label', at=[.2692, .4734, TOP+.0043], yaw=30., **loose('plastic', .03)),
        dict(name='bottle_4', model='water_bottle_with_label', at=[.3304, .3900, TOP+.0043], yaw=60., **loose('plastic', .03)),
        dict(name='book', model=('block', dict(size=(.215, .140, .020), r=.001, rgb=(.80, .72, .04), rough=.4)), at=[0.53, 0.1584, TOP+.0043], yaw=-24.2),
        dict(name='cards', model=('block', dict(size=(.090, .062, .018), r=.002, rgb=(.72, .08, .04), rough=.4)), at=[0.6689, 0.1113, TOP+.0043], yaw=65.8),
        dict(name='bag', model='white_paper_bag', at=[.7800, .5400, TOP+.0002], yaw=70.),
        dict(name='counter', model='day_kitchen', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.913, 4))), at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('bottle_out_of_carton'),
)


def success(r):
    p = r.points('bottle')
    q = (p[:, :2]-TRAY) @ np.array([[c, -s], [s, c]])           # in the low box's frame: inside it is 377 x 302 mm wide
    return dict(in_low_box=np.abs(q[:, 0]).max() < .1885 and np.abs(q[:, 1]).max() < .151, stands=r.tilt('bottle') < 5 and TOP < p[:, 2].min() < TOP+.0085, put_down=r.falls('bottle') < 1.,
                hand_away=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04, still=r.speed('bottle', last=.4) < .03)
