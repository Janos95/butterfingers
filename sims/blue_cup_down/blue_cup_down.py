"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-07/Sun_May__7_16%3A51%3A11_2023/recordings/MP4/23897859.mp4 | 0–3.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a blue plastic cup down from a microwave and set it on the table.
Recording: DROID ILIAD+sbd7d2c6+2023-05-07-16h-51m-11s (16.8 s, a person teleoperates a Franka, CC-BY 4.0).

6.7 s the jaws close on the cup's rim, the hand leaning 27 degrees; 7.3 up from the microwave, 63 cm down and to the right (as the arm sees it), with a halt on the way; 13.8 it stands on the table before the wire box, 14.1 let go.
Measured: cup by the circles of rim and foot in both room cameras at the start and the end (1 to 2 px; 85 mm wide, 114 high), table by seven marks seen in both (level to 2 mm over 40 cm), microwave, wire box, marker, pot by
corners and rims; the drawn scene lies on the video.
In the sim the cup ends 9 mm from its place in the video.
The path of the recorded hand is unedited.
Guesses: the weights (cup 70 g), the cup's wall (2.8 mm; the jaws read 4), the lid's height, the lab behind.
The wire box is drawn with closed dark walls.
The microwave is fixed, nobody touches it.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

T = -.1324                                               # the table's top
MW = .1645                                               # the microwave's top
A = np.radians(11.7)                                     # the table's direction
CORNER = np.array([.204, .420])                          # its near left corner

scene = dict(
    title='Take the blue cup down from the microwave and set it on the table', task='blue_cup_down', exposure=1.9,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.004, full=True, points=.005))),
    objects=[
        dict(name='cup', model='microwave_blue_cup', at=[.7574, .3140, MW+.0003], **loose('plastic', .070)),
        dict(name='microwave', model=('red_microwave', dict(h=MW-T-.0004)), at=[.638, .447, T+.0002], yaw=-74.6),
        dict(name='box', model='wire_box', at=[.660, -.149, T+.0012], yaw=-98., **loose('metal', .18)),
        dict(name='marker', model='red_marker', at=[.6187, .150, T+.0002], yaw=-53.4, **loose('plastic', .022)),
        dict(name='pot', model=('toothbrush_small_pot', dict(r=.058, height=.052)), at=[.934, -.219, T+.0018]),
        dict(name='lid', model='microwave_small_lid', at=[.552, -.366, T+.0018]),
        dict(name='table', model='microwave_work_table', at=[*CORNER.tolist(), T], yaw=11.7),
        dict(name='lab', model='microwave_dark_lab', at=[0, 0, 0]),
        dict(name='stand', model=('robot_stand', dict(ground=-.852)), at=[0, 0, 0]),
    ],
    views=views('blue_cup_down'),
)


def success(r):
    p = r.points('cup')
    x, y = r.frame('cup')[1][:2]
    low = p[:, 2].min()-T
    return dict(on_table=bool(-.003 < low < .006), rests=settled(r, 'cup'), put_down=r.falls('cup') < 1.3, still=r.speed('cup') < .03,
                let_go=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .05, x_mm=1e3*x, y_mm=1e3*y, low_mm=1e3*low)
