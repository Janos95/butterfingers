"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-06-23/Fri_Jun_23_20%3A58%3A58_2023/recordings/MP4/27085680.mp4 | 0–3.98 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the blue cup up on the grey plate. Recording: DROID PennPAL+acda9df3+2023-06-23-20h-58m-58s (17 s, a person teleoperates a Franka, CC-BY 4.0).

In the video: the blue plastic cup lies on the plate, its mouth to the arm and away from camera 27085680. At 7.3 s one finger goes into the mouth and the other over the cup, the jaws shut on its wall (7.9 s), lift it 6 cm, turn it
upright on the way (9 to 13 s) and set it down on its foot 9 cm nearer to the plate's middle (13.7 s); open, up and away.

Measured in one fit: the rims and feet of three cups and the plate's rim in both room pictures and in three pictures of the wrist camera, 1 to 4 px (the plate up to 8: it is not quite round, 125 to 134 mm). The table rises .005 along x and .013
along y of the arm. The lying cup: axis 139.8 degrees, raised by 11.8, 1 to 8 px;
here it lies 8 mm nearer to the plate's middle and raised by 9.8, as its cone lies on the floor of this plate, and the plate reaches 132 mm from its middle. Table corner, basket, pots, burger by clicks in one or two pictures, 1 to 3 cm.
Cups, plate, tray, saucepan, basket, oven and table are the models of the other sims of this lab (June to August 2023).
Guessed: weights, friction as in the table, the room behind. Left out: the fries in the green cup, the toy melon, the aubergine and the marks of black tape.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0322, -.0747, .1401, .00025, .98802, .15428, .00207], 370.1, 0.   # the wrist camera of this lab three days before
TOP = .0092                                              # the table
PLATE = .6051, -.1549
FLOOR = .0038                                            # of the plate over the table

scene = dict(
    title='Stand the blue cup up on the grey plate', task='blue_cup_up_on_plate', exposure=1.,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0026, full=True, points=.005))),
    objects=[
        dict(name='cup', model=('blue_desk_cup', dict(rgb=(.030, .020, .24))), at=[.5961, -.2428, .0378], quat=[-.2707, .5844, .6938, -.3224], **loose('plastic', .040)),
        dict(name='plate', model=('fry_plate', dict(r=.1320, floor=.1000)), at=[*PLATE, TOP+.0002], **loose('plastic', .110)),
        dict(name='green_cup', model=('small_toy_cup', dict(r=.0387, foot=.0250, height=.0790, rgb=(.02, .42, .11))), at=[.4785, -.2940, TOP+.0002], **loose('plastic', .040)),
        dict(name='orange_cup', model=('small_toy_cup', dict(r=.0387, foot=.0250, height=.0790, rgb=(.88, .36, .0))), at=[.5132, -.0175, TOP+.0002], **loose('plastic', .040)),
        dict(name='tray', model='fry_tray', at=[.3940, -.1200, TOP+.0002], yaw=86.4, **loose('plastic', .120)),
        dict(name='pot', model='toy_pot', at=[.7270, -.3600, TOP+.0002], yaw=-88.),
        dict(name='pan', model=('toy_pan', dict(r=.0560)), at=[.8790, -.2680, TOP+.0002], yaw=-32.),
        dict(name='bowl', model='small_cream_bowl', at=[.8800, -.4350, TOP+.0002]),
        dict(name='lid_pot', model='blue_pot', at=[.9400, -.0950, TOP+.0002], yaw=30.),
        dict(name='lid', model='toy_lid', at=[.9400, -.0950, TOP+.0706], yaw=60.),
        dict(name='burger', model=('toy_burger', dict(r=.0520, height=.0660)), at=[.4450, -.4370, TOP+.0002]),
        dict(name='basket', model='red_basket', at=[.7250, .0370, TOP+.0002], yaw=-15.5),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.6680, .3270, TOP+.0002], yaw=63.4),
        dict(name='table', model=('breakfast_table', dict(depth=.953, y0=-.900, y1=1.20)), at=[.2350, 0, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('blue_cup_up_on_plate'),
)


def success(r):
    p, b, f = r.frame('cup')[1], r.track('plate'), r.frame('plate')[1]
    hand = np.linalg.norm(r.points('cup')-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('cup') < 1.3, upright=r.tilt('cup') < 6, on_plate=np.hypot(*(p-f)[:2]) < .070 and abs(p[2]-TOP-FLOOR) < .005, plate_stays=r.tilt('plate') < 30 and np.linalg.norm((b[-1]-b[0])[:2]) < .06,
                still=r.speed('cup', last=.3) < .03, released=hand > .02,
                tilt=r.tilt('cup'), off_middle_mm=1e3*np.hypot(*(p-f)[:2]), x_mm=1e3*p[0], y_mm=1e3*p[1], plate_mm=1e3*np.linalg.norm((b[-1]-b[0])[:2]), fall=r.falls('cup'), hand_mm=1e3*hand)
