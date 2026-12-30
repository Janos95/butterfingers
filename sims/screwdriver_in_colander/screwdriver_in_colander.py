"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-07/Tue_Nov__7_16%3A46%3A01_2023/recordings/MP4/20252535.mp4 | 0–3.22 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the screwdriver into the white colander. Recording: DROID TRI+52ca9b6a+2023-11-07-16h-46m-01s (13.6 s; a person teleoperates a Franka, CC-BY 4.0).

The hand comes down over a dark wooden bar, takes the lying screwdriver by the thick end of its handle (6.2 s, 30 mm), lifts it 14 cm, carries it 40 cm back over the lower maple table and lets it go
low in the colander (12.2 s), where it lies across, the blade up the wall: allowed.
Measured: colander, both steel bowls, mugs, bottles and the band by their outlines in both room cameras (0 to 3 px, the colander's rim 1 px), the screwdriver's two ends in five wrist and both room pictures
(1 to 5 mm), table and bar by their edges. The room cameras were nudged by .2 degrees and .3 mm so that three clicked points agree. The arm's table is level within a degree.
Guesses: weights (screwdriver 90 g, colander 220 g), what lies behind the bar and the room, only roughly alike. The slits are painted, not cut.
Not there: the cutlery in the steel bowl, the black clamp at the table's end, the camera mount on the black bag, most things on the worktop."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, BAR = .0435, .2040

scene = dict(
    title='Put the screwdriver in the white colander, letting go no higher than its rim', task='screwdriver_in_colander', exposure=0.,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='bar_kitchen', at=[0, 0, 0]),
        dict(name='driver', model='colander_screwdriver', at=[.8472, .1591, BAR+.0152], yaw=157.5, **loose('plastic', .09)),
        dict(name='colander', model='white_colander', at=[.5112, .0705, TOP+.0002], yaw=10., **loose('plastic', .22)),
        dict(name='bowl', model='mixing_bowl', at=[.6020, -.2173, TOP+.0002], **loose('metal', .35)),
        dict(name='bottle', model='sanitizer', at=[.8000, -.0490, BAR+.0002], yaw=82., **loose('plastic', .20)),
        dict(name='mug', model='wall_white_mug', at=[.6560, -.4100, TOP+.0002], yaw=-50., **loose('glaze', .35)),
        dict(name='shirts', model=('mixing_bowl', dict(r=.1061, height=.1115, shirts=True)), at=[.4616, .3107, TOP+.0002]),
        dict(name='other_mug', model='wall_white_mug', at=[.8380, -.2750, BAR+.0002], yaw=160.),
        dict(name='water', model='clear_water_bottle', at=[.7083, .4079, BAR+.0002]),
        dict(name='bag', model='black_bag', at=[.7650, .2350, BAR+.0002]),
        dict(name='scoop', model='turquoise_scoop', at=[.8150, .3000, BAR+.0480], yaw=-98.),
        dict(name='tray', model=('foil_tray', dict(size=(.360, .260), foot=(.310, .210), height=.062)), at=[.8700, .6000, BAR+.0002], yaw=5.),
        dict(name='sheet', model=('colander_sheet', dict(size=(.200, .171, .0006))), at=[.4188, -.2300, TOP+.0002], yaw=-10.5),
        dict(name='band', model='wristband', at=[.3986, -.0906, TOP+.0002]),
        dict(name='book', model=('colander_sheet', dict(size=(.200, .120, .0140), rgb=(.16, .20, .30))), at=[1.0100, -.3300, BAR+.0002], yaw=8.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('screwdriver_in_colander'),
)


def success(r):
    d = r.points('driver', 'colander')                   # in the colander's frame: floor 4 mm, rim 153 mm high, 118 mm from the middle; the blade may stand up over the rim, and it may lean across the inside. The hand lets go at the rim: 10 cm of fall
    c, start = r.frame('colander')[1], r.frame('colander', 0)[1]
    grip = d[r.points('driver', 'driver')[:, 0] < .0486]
    return dict(in_colander=np.linalg.norm(grip[:, :2], axis=1).max() < .112 and grip[:, 2].max() < .125 and .002 < d[:, 2].min() < .060, colander_stands=r.tilt('colander') < 30 and np.linalg.norm(c-start) < .06,
                put_down=r.falls('driver') < 1.4 and r.falls('colander') < 1., hand_away=np.linalg.norm(r.points('driver')-r.frame('hand')[1], axis=1).min() > .04, still=r.speed('driver', last=.4) < .03)
