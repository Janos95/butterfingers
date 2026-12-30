"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-08/Tue_Aug__8_09%3A46%3A48_2023/recordings/MP4/23404442.mp4 | 0–2.38 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Slide the lid over the clear box.
Recording: DROID TRI+938130c4+2023-08-08-09h-46m-48s, its first 9.5 s of 12 (a person teleoperates a Franka, CC-BY 4.0); then the hand goes straight up.
The lid lies on the box, half beside it.
The open hand presses on it from above (from 3 s) and draws it towards the arm (3.5 to 9.5 s) until it lies over the box.
No grip: friction alone moves it.
In the recording the hand slides 6 cm back over the lid before it lifts; ours is stiffer than the real one, presses harder there and would draw the lid back with it: left out.
Box and lid are those of box_lid_pushed_off (clear_box, lids_box_lid).
Measured in both room cameras: the lid at start and end, the box, bottle, spray, table edge (3 to 10 mm); book, tray, blocks, plate and tissue box in one.
The lid starts 13 mm further on the box than in the video, or it would tip off.
The real lid has a groove for the box's rim: ours has a rail along each long side, which keeps it straight as in the video, and none at the ends, where the
real one rides up on the rim; so ours lies up to 1 cm lower at the start.
The table is 9 mm higher than the clicks say, so that the finger tips touch the lid as long as in the video (pump_cap_off, same table and morning: 11 mm).
In the video the lid ends 18 mm short of the box's end and the box is drawn along by 2 cm; here 26 and 0.4 cm.
Guesses: weights (lid 160 g, box with toys 800 g).
Its open fingers go down
behind the lid's far edge and push it straight home (made as a path of the recorded hand, then tools.retarget; do not run that again on the recorded path).
The rule: the lid lies on the rim, straight, at most 35 of its 334 mm short, and the box was not dragged by 5 cm.
From half way it is 75 mm short.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.1915                                             # the table's top
TUB, YAW, OUT = (.4163, .2598), 34.5, .155               # the clear box, its long side away from the arm to the left; how far the lid stands out over its far end
EDGE = ((.235, 2.3), (.240, 1.2), (.243, .30), (.248, .06), (.249, -.08), (.252, -.28), (.250, -.47), (.300, -.585), (.375, -.627), (.612, -.632), (.820, -.620), (1.050, -.560), (1.250, -.420), (1.380, -.200), (1.440, .200), (1.470, 1.2), (1.470, 2.3))
THINGS = (('book', .462, -.356, -72.2, (.176, .240, .0485)), ('remote', .354, -.049, -35.4), ('plate', .477, -.067, 60), ('tray', .617, .124, 35), ('tissue', .806, .009, 3), ('block', .556, .058, 35, (.031, .031, .062), 'blue'),
          ('block', .690, -.0325, 20, (.031, .031, .031), 'red'), ('block', .650, .010, 50, (.031, .031, .031), 'yellow'), ('block', .628, -.050, 10, (.031, .031, .031), 'red'), ('slab', .882, .491, 32, (.13, .19, .035), (.02, .021, .025)))


def along(d):
    a = np.radians(YAW)
    return [TUB[0]+np.cos(a)*d, TUB[1]+np.sin(a)*d]


scene = dict(
    title='Slide the white lid of the clear box nearly shut', task='box_lid_shut', exposure=.4, then=dict(seconds=1.5, move=(0, 0, .12)),
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.085, full=True, points=.005))),
    objects=[
        dict(name='table', model=('oval_table_room', dict(things=THINGS, edge=EDGE)), at=[0, 0, TOP]),
        dict(name='tub', model='clear_box', at=[*TUB, TOP+.0002], yaw=YAW, **loose('plastic', .80)),
        dict(name='lid', model='remote_box_lid', at=[*along(OUT), TOP+.0002+.1162], yaw=YAW, **loose('plastic', .16)),
        dict(name='sorter', model='sorter_box', at=[.749, -.1665, TOP+.0002], yaw=-42),
        dict(name='bottle', model='yeti', at=[.5511, -.1522, TOP+.0002]),
        dict(name='spray', model='green_spray', at=[.4775, .0816, TOP+.0002], yaw=70),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('box_lid_shut'),
)


def success(r):
    (_, o), (R, t), (Q, p) = r.frame('tub', 0), r.frame('tub'), r.frame('lid')
    off, turn = R.T @ (p-t), R.T @ Q
    slant = np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))
    return dict(lid_covers=abs(off[0]) < .035 and abs(off[1]) < .015 and abs(slant) < 6, lid_on_rim=abs(off[2]-.1162) < .003 and r.tilt('lid') < 3, box_stands=r.tilt('tub') < 30 and abs(t[2]-TOP) < .06 and np.linalg.norm(t[:2]-o[:2]) < .06,
                still=max(r.speed(n, last=.4) for n in ('lid', 'tub')) < .03, hand_away=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .06,
                short_mm=1e3*off[0], aside_mm=1e3*off[1], slant=slant, box_moved_mm=1e3*np.linalg.norm(t[:2]-o[:2]))
