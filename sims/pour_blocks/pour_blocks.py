"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/AUTOLab/success/2023-12-13/Wed_Dec_13_22%3A48%3A48_2023/recordings/MP4/22008760.mp4 | 0–3.783 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A black bowl with painted wooden blocks is picked up by its rim, tipped over a white plate until all of them have fallen out, and set down again. The first pour for training.

Rebuilt from DROID AUTOLab+7cb094d5+2023-12-13-22h-48m-48s (CC-BY 4.0), a meeting room at night: 4.3 s the jaws shut on the rim, 9.8 to 10.4 s the blocks fall (the hand tips by 102 degrees), 13.8 s the bowl stands again and is
let go. In the video all six pieces land on the plate.
Cameras: all three fitted together to the bowl's rim (on the table and in the hand), plate, table edges, tub and blocks of the sister recording 22h-51m-14s from the same places: 1 to 2 px in the room cameras, 4 to 5 in the
wrist's. The places on the table are corrected by what the cameras are off at the grip. `seen_arm` calls camera 24400334 WRONG (7.6 px at the grip, 6 mm); the bowl's rim agrees.
Path: recorded, with `firm`: the jaws were told .977 and eased to .93 while they were still closing on the 3 mm wall.
Friction from the table of materials, checked and not changed: in the wrist picture the small green block begins to creep in the bowl at 6.1 s, at 15 to 23 degrees; ours holds up to 19.
How the pieces lie: measured in the wrist picture at 3 s, to 4 mm and 10 degrees. That matters, for the bowl already swings back while the last piece leaves it: of 24 layouts within this error, 4 tries each, all four pieces land
in 51 % of the tries with the hand and 61 % with the Franka. Taken: one 3 to 5 mm from the measured places that ends as the video does. The recorded path is that tight, not the rule: a slower pour can do it from any layout.
Left out: a second green and a second yellow block (at most six loose things), the rubber band round one finger. Guessed: weights, what the walls hide.
`ready --physics` DOUBTFUL: 25 of 32 with bowl and pieces 5 mm and 4 degrees off; with friction x1.5 3 of 8."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

LENS = [.0310, -.0755, .1376, -.00327, .98697, .16084, .00075], 366.1, 0.         # the wrist camera: finger pins and the bowl's rim
TOP = .0628                                              # the table
BOWL, PLATE = (.5580, -.0890), (.6420, .0800)

PIECES = 'big_block', 'small_block', 'yellow_block', 'disc'


def lying(x, y, z, *q):
    """At rest in the bowl: place from the bowl's middle, and how it is turned (x, y, z, w)."""
    return dict(at=[BOWL[0]+x, BOWL[1]+y, TOP+z], quat=list(q))


scene = dict(
    title='Pour the wooden blocks from the black bowl onto the white plate and set the empty bowl back upright', task='pour_blocks', exposure=1.6,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0050, full=True, points=.005))),
    objects=[
        dict(name='bowl', model='pour_bowl', at=[*BOWL, TOP+.0002], **loose('plastic', .125)),
        dict(name='plate', model=('paper_plate', dict(r=.1134, h=.0200)), at=[*PLATE, TOP+.0002], **loose('paper', .015)),
        dict(name='big_block', model='pour_block', **lying(-.0303, -.0083, .0052, .0229, .0332, .2936, .9551), **loose('wood', .022)),
        dict(name='small_block', model=('pour_block', dict(size=(.0333, .0269, .0216), veneer=False)), **lying(.0330, -.0079, .0038, -.0148, -.0126, .6494, .7602), **loose('wood', .012)),
        dict(name='yellow_block', model=('pour_block', dict(size=(.0330, .0310, .0160), rgb=(.80, .72, .02), veneer=False)), **lying(-.0011, -.0292, .0039, -.0066, .0178, .3362, .9416), **loose('wood', .010)),
        dict(name='disc', model='pour_ring', **lying(-.0344, .0342, .0104, .1210, .1635, .0390, .9783), **loose('wood', .008)),
        dict(name='table', model='pour_table', at=[0, 0, TOP]),
        dict(name='tub', model='pour_tub', at=[1.319, -.081, TOP+.0002], yaw=74.7),
        dict(name='bag', model='pour_bag', at=[1.190, .205, TOP+.0002], yaw=15.),
        dict(name='band', model='pour_band', at=[1.077, .361, TOP+.0002], yaw=30.),
        dict(name='room', model='pour_room', at=[0, 0, TOP]),
        dict(name='stand', model=('ring_sorting_stand', dict(ground=round(TOP-.735, 4))), at=[0, 0, 0]),
    ],
    views=views('pour_blocks'),
)


def success(r):
    c, top = r.frame('plate')[1], r.frame('plate')[1][2]
    P = {n: r.points(n) for n in PIECES}
    on = {n: np.hypot(*(p.mean(0)-c)[:2]) < .10 and p[:, 2].min() < top+.030 for n, p in P.items()}
    b = r.frame('bowl')[1]
    return dict({f'{n}_on_plate': bool(v) for n, v in on.items()}, calm=max(r.speed(n) for n in (*P, 'bowl')) < .05, bowl_down=abs(b[2]-TOP) < .002 and r.tilt('bowl') < 5,
                poured_by_hand=r.poured_by_hand('bowl') > .8, put_down=r.falls('bowl') < 1., released=np.linalg.norm(r.points('bowl')-r.frame('hand')[1], axis=1).min() > .02, plate_x=1e3*c[0], plate_y=1e3*c[1], bowl_x=1e3*b[0], bowl_y=1e3*b[1])
