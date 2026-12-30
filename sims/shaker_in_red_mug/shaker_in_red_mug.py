"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/REAL/success/2023-05-17/Wed_May_17_11%3A13%3A14_2023/recordings/MP4/20540549.mp4 | 0–2.98 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the white shaker into the red mug. Recording: DROID REAL+4dbb5646+2023-05-17-11h-13m-14s (13 s; a person teleoperates a Franka, CC-BY 4.0).

The hand comes down over the shaker, one finger low over the rim of the small steel pot beside it, takes it just under its cap (7.2 s, 37 mm), lifts it 11 cm, carries it 16 cm and lets it drop
the last 3 cm into the mug (10.8 s), where it leans against the wall; in the sim it ends upright or leaning.
Measured in both room cameras by outlines: shaker, both mugs, bowl, pot with lid, steel jug (0 to 2 px), the tray's corners and the table's edge (1 cm).
The table with tray, bowl, plate and board is that of white_mug_side, five hours later. Guesses: all weights (shaker 60 g, mug 260 g); the room is only roughly alike.
Not there: the spatula in the white mug, the cutlery and the napkin on the plate, the green bottle, the clear cup and the sieve.
From the outside camera the shaker in the mug is half hidden by the mug's wall, as it must be."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TABLE = -.1840
TRAY = TABLE+.0060

scene = dict(
    title='Put the white shaker in the red mug', task='shaker_in_red_mug', exposure=.15,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.036, full=True, points=.005))),
    objects=[
        dict(name='shaker', model='white_shaker', at=[.5706, .1016, TRAY+.0002], **loose('plastic', .06)),
        dict(name='red_mug', model='colander_red_mug', at=[.5425, .2636, TRAY+.0004], yaw=75., **loose('glaze', .26)),
        dict(name='pot', model=('silver_pot', dict(r=.0468, height=.0390, lip=.0490)), at=[.5526, .0302, TRAY+.0002], yaw=-20., **loose('metal', .16)),
        dict(name='lid', model=('small_knob_lid', dict(r=.0500)), at=[.5526, .0302, TRAY+.0403], **loose('metal', .05)),
        dict(name='white_mug', model=('cafe_white_mug', dict(r=.0403, height=.100)), at=[.6375, .1841, TRAY+.0006], yaw=62., **loose('glaze', .32)),
        dict(name='bowl', model=('cafe_red_bowl', dict(r=.0818)), at=[.7116, .0615, TRAY]),
        dict(name='cloth', model=('cafe_cloth', dict(size=(.115, .180))), at=[.4590, .1480, TRAY], yaw=10.),
        dict(name='tray', model=('cafe_white_tray', dict(size=(.470, .650))), at=[.5670, .0700, TABLE]),
        dict(name='jug', model=('silver_pot', dict(r=.0433, height=.1000, lip=.0450)), at=[.9100, .2636, TABLE], yaw=80.),
        dict(name='plate', model=('cafe_red_plate', dict(r=.112)), at=[.9900, .0560, TABLE]),
        dict(name='board', model='button_board', at=[.6850, -.3440, TABLE]),
        dict(name='grey_shaker', model='small_shaker', at=[.9300, -.2300, TABLE]),
        dict(name='tomato', model='cafe_tomato', at=[1.0300, -.1400, TABLE]),
        dict(name='table', model=('cafe_table', dict(r=.452)), at=[.6900, .0750, TABLE]),
        dict(name='stand', model='cafe_stand', at=[0, 0, 0]),
        dict(name='room', model='cafe_room', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('shaker_in_red_mug'),
)


def success(r):
    s = r.points('shaker', 'red_mug')                    # in the mug's frame: floor 4 mm, rim 80 mm high, 37 mm from the middle; the shaker leans in it
    mug, start = r.frame('red_mug')[1], r.frame('red_mug', 0)[1]
    return dict(in_mug=np.linalg.norm(s[:, :2], axis=1).max() < .056 and .003 < s[:, 2].min() < .025 and s[:, 2].mean() < .070, mug_stands=r.tilt('red_mug') < 30 and np.linalg.norm(mug-start) < .06,
                put_down=r.falls('shaker') < 1., hand_away=np.linalg.norm(r.points('shaker')-r.frame('hand')[1], axis=1).min() > .04, still=r.speed('shaker', last=.4) < .03)
