"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-10-11/Wed_Oct_11_02%3A12%3A15_2023/recordings/MP4/27432424.mp4 | 0–4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand a fallen water bottle up by its cap. Recording: DROID IPRL+5085c3ce+2023-10-11-02h-12m-15s (a person teleoperates a Franka, CC-BY 4.0).

The arm takes the recorded joint angles. The jaws close on the blue cap of the lying bottle, 31 mm wide by the recording, swing the bottle up round it, stand it on the low counter and let go.
Counter, cap and foot from both room cameras (fitted on the recording of 02h-10m-59s) and the wrist's, 3 to 9 mm. Touchy: the bottle swings round a cap held by its rear half; 26 of 32 at 3 mm, `ready --physics` DOUBTFUL (22 of 32 with the bottle off by 5 mm and 4 degrees), pinch 163 N.
Left out: the water in it (310 g: the video shows it half full; here the weight is spread evenly, not low as in reality) and a second bottle that lies behind it. The clear plastic is drawn pale and solid. The room is dark in the video too."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = .033                                                      # the low counter above the arm's base
TURN = np.radians(25.2)                                         # from the cap to the foot, seen from above
# the cap's middle; by the room's cameras it is 9 mm nearer to the arm, but there the recorded hand stands off by as much, and the
# picture at the grip shows the pads on the rear half of the cap: the hand decides
CAP, HEIGHT, SIDE = np.array([.4252, .0953]), .1825, .0595
FOOT = CAP+(HEIGHT-.0100)*np.array([np.cos(TURN), np.sin(TURN)])


def lying(a):
    """Quaternion (xyzw): the bottle's own z along -a, its x up."""
    z, x = np.array([-np.cos(a), -np.sin(a), 0]), np.array([0, 0, 1.])
    m = np.array([x, np.cross(z, x), z]).T
    w = np.sqrt(max(1+np.trace(m), 1e-12))/2
    return [float((m[2, 1]-m[1, 2])/(4*w)), float((m[0, 2]-m[2, 0])/(4*w)), float((m[1, 0]-m[0, 1])/(4*w)), float(w)]


scene = dict(
    title='Stand the fallen water bottle upright on the counter', task='water_bottle_up', exposure=1.7,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.031, full=True))),
    objects=[
        dict(name='bottle', model='water_bottle_with_label', at=[*map(float, FOOT), TOP+SIDE/2+.0002], quat=lying(TURN), **loose('plastic', .31)),
        dict(name='counter', model='peninsula', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.913, 4))), at=[0, 0, 0]),
    ],
    views=views('water_bottle_up'), real={'bottle': 0.},          # its foot never leaves the counter: 0 to 1 mm in both room cameras
)


def success(r):
    p = r.points('bottle')
    return dict(upright=r.tilt('bottle') < 4, on_counter=-.003 < p[:, 2].min()-TOP < .004, put_down=r.falls('bottle') < 1., still=r.speed('bottle') < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04, tilt_deg=r.tilt('bottle'))
