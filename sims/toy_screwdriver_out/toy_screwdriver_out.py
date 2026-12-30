"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-07/Sun_May__7_17%3A03%3A57_2023/recordings/MP4/23897859.mp4 | 0–2.17 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the red toy screwdriver out of its hole in a wooden tool box and lay it on the table. Recording: DROID ILIAD+sbd7d2c6+2023-05-07-17h-03m-57s (9.4 s; a person teleoperates a Franka, CC-BY 4.0).

0.0  bamboo table before a play kitchen: the tool box with the screwdriver upright in the last of five holes in its plank, teal mug, blue cup, box of picture books
3.2  the open hand comes down over the handle, closes at 5.2 (25 mm)
5.4  pulls it straight up out of the hole (the shank goes 5 cm down), carries it over the box to the front, tilting it to 40 degrees
7.7  the tip touches the table, the hand opens with the handle still 6 cm up: it drops flat beside the mug, 8.0 s
Measured: plank, ends and holes of the box and the handle by clicks in both room cameras (rays within 2 mm), the table from grain matched between wrist pictures (626 points, 1.6 mm); the shank's length and width by the wrist's last picture
against the handle. It lies at (.504, -.020), in the video (last wrist picture) 4 cm further right, at (.504, -.060).
Guessed: weights (screwdriver 45 g, box 700 g), the hole's play (1.1 mm all round), everything behind the table (the play kitchen by three clicks)."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, base, views
from engine.materials import loose

TOP = -.0863                                              # the table
BOX, YAW = np.array([.7475, -.1114]), -112.8              # the tool box: middle of its plank, its long side
HOLE = (.0785, -.0045, .1077)                             # the screwdriver's hole in the box's own frame


def there(x, y, z=0.):
    a = np.radians(YAW)
    return [BOX[0]+x*np.cos(a)-y*np.sin(a), BOX[1]+x*np.sin(a)+y*np.cos(a), TOP+z+.0003]


scene = dict(
    title='Pull the red toy screwdriver out of the wooden tool box and lay it on the table', task='toy_screwdriver_out', exposure=2.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0250, full=True, points=.005))),
    objects=[
        dict(name='screwdriver', model='toy_screwdriver', at=there(*HOLE), yaw=YAW, **loose('plastic', .045)),
        dict(name='tool_box', model='toy_tool_box', at=there(0, 0), yaw=YAW, **loose('wood', .70)),
        dict(name='things', model='toy_things', at=[0, 0, TOP]),
        dict(name='table', model='bamboo_table', at=[0, 0, TOP]),
        dict(name='lab', model='dark_lab', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.80)), at=[0, 0, 0], quat=mat_quat(base('toy_screwdriver_out')[0]).tolist()),
    ],
    views=views('toy_screwdriver_out'),
)


def success(r):
    p, b = r.points('screwdriver'), r.track('tool_box')
    return dict(on_table=-.003 < p[:, 2].min()-TOP < .004, lies=abs(r.tilt('screwdriver')-90) < 12, box_stays=np.linalg.norm(b[-1]-b[0]) < .06 and r.tilt('tool_box') < 30, put_down=r.falls('screwdriver') < 1., still=r.speed('screwdriver') < .03,
                hand_off=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .04)
