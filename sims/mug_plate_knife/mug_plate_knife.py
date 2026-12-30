"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-25/Wed_Oct_25_17%3A06%3A54_2023/recordings/MP4/28451778.mp4 | 0–7.57 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID TRI+52ca9b6a+2023-10-25-17h-06m-54s, 32 s (CC-BY 4.0): a mug is put on the plate by its ear, then the white plastic knife is taken from the table and stood in it.

Table, mug, plate, knife and spoon measured by rays from the two room cameras; the knife's outline (16 mm handle, 9 mm neck, a shoulder where the blade begins) from the hand's picture: with a straight handle it turned
differently in the jaws and fell beside the mug in two of three plays.
`back`: only the Franka's hand, only while it holds the mug (until 17.5 s). The recorded fingers hold the ear 24 mm above their tips, over the Franka's pads, which are 21 mm high; so its hand stays 12 mm back. For the knife the tips are where they were.
Not measured: the weights (mug 330 g, plate 420 g, knife 5 g, spoon 25 g); what stands on the table and is not touched is fixed.
With friction x1.5 only 3 of 8 plays pass (x0.7: 8 of 8). The spoon stands in the mug, so the outside camera sees a third of it; the task does not speak of it."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0045                                             # the cloth
FLOOR = TOP-.769
CORNER, TURN = (.2520, -.1330), 57.6                     # the table's corner beside the arm, the way of its long side
MUG, PLATE, KNIFE = (.6188, -.0805), (.5968, .0887), (.6819, -.1530)       # KNIFE: the end of its handle; the spoon as it leans once it has settled in the mug


def on(x, y):
    """A point of the table's frame in the arm's."""
    c, s = np.cos(np.radians(TURN)), np.sin(np.radians(TURN))
    return float(CORNER[0]+c*x-s*y), float(CORNER[1]+s*x+c*y)


scene = dict(
    title='Put the mug on the plate and stand the white knife in the mug', task='mug_plate_knife', exposure=0., back=.012*np.clip((17.5-np.arange(3226)/100)/2, 0, 1),        # the ear is held 24 mm above the tips of the recorded hand, over the Franka's short pads; the knife at the tips
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0186, full=True, points=.005))),
    objects=[
        dict(name='room', model='lemon_room', at=[.0734, .1895, FLOOR+.7956], yaw=21.1),
        dict(name='table', model=('lemon_table', dict(L=1.62, W=.900)), at=[*CORNER, TOP], yaw=TURN),
        dict(name='plate', model='tape_white_plate', at=[*PLATE, TOP+.0002], **loose('glaze', .42)),
        dict(name='mug', model='tall_flower_mug', at=[*MUG, TOP+.0002], yaw=-162.7, **loose('glaze', .33)),
        dict(name='knife', model='plastic_knife', at=[*KNIFE, TOP+.0002], yaw=-171., **loose('plastic', .005)),
        dict(name='spoon', model='teaspoon', at=[.60624, -.13043, .11402], quat=[-.31514, .38465, .52434, .69123], **loose('metal', .025)),
        dict(name='things', model='tape_lemon_things', at=[0, 0, TOP]),
        *[dict(name=f'chair_{i}', model='lattice_chair', at=[*on(x, y), FLOOR+.0004], yaw=TURN+a) for i, (x, y, a) in enumerate(((.85, .42, -90), (.50, -1.33, 90), (2.02, -.40, 180)))],
        dict(name='stand', model=('robot_stand', dict(x1=.128, ground=FLOOR+.0004)), at=[0, 0, 0]),
    ],
    views=views('mug_plate_knife'),
)


def success(r):
    R, m = r.frame('mug')
    p, k = r.frame('plate')[1], (r.points('knife')-m)@R                                 # the knife as the mug sees it
    side, low = float(np.hypot(*(m-p)[:2])), k[np.argmin(k[:, 2])]
    hand = min(np.linalg.norm(r.points(n)-r.frame('hand')[1], axis=1).min() for n in ('mug', 'knife'))
    return dict(mug_on_plate=side < .035 and .008 < m[2]-p[2] < .016, mug_stands=r.tilt('mug') < 5, plate_stands=r.tilt('plate') < 30 and abs(p[2]-TOP) < .06,
                knife_in_mug=low[2] < .030 and np.hypot(*low[:2]) < .037, knife_off_table=r.points('knife')[:, 2].min() > TOP+.010,
                put_down=r.falls('mug') < 1. and r.falls('plate') < 1. and r.falls('knife') < 1.4 and r.falls('spoon') < 1., still=max(r.speed(n) for n in ('mug', 'plate', 'knife')) < .03, hand_clear=hand > .02,
                side_mm=1e3*side, knife_low_mm=1e3*low[2], hand_mm=1e3*hand, fall_mug=r.falls('mug'), fall_knife=r.falls('knife'), mug_x=1e3*m[0], mug_y=1e3*m[1])
