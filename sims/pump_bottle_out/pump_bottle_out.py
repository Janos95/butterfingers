"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-08-07/Mon_Aug__7_15%3A27%3A51_2023/recordings/MP4/23404442.mp4 | 0–2.55 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the pump bottle out of the clear box and stand it on the table. DROID TRI+938130c4+2023-08-07-15h-27m-51s, its first 10.2 s of 16.2, then the hand rests for 1 s.

The bottle stands in the open half of the box, whose white lid is pushed half back and lies loose on the rim; a yellow steel bottle and a packet lie in the box. The jaws take the head of the pump
(16 mm), lift the bottle over the box's wall and stand it on the table behind the carton. In the recording the hand then pushes the lid shut: left out, because the real finger bends by 2 cm
while it presses and the hand of the engine does not; it presses with 60 N, drags the box along and leaves the lid 2 cm open.
Measured: the box's outline (4 corners, two cameras), the lid's, the pump's head and the bottle's foot; the box is clear and is drawn pale. Weights are guesses.
The real box turns by 5 degrees when the bottle is pulled out, here it stays. The jaws let go
while the foot is still 3 cm over the table, so the bottle drops that far (0.5 m/s) and stays upright."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.1755                                             # the table's top
TUB, YAW = (.7410, .0505), -65.0                         # the clear box; its long side points away from the arm to the right
LID, LYAW = (.7862, -.0485), -62.8
THINGS = (('book', .5135, .0309, -64.6, (.176, .226, .0485)), ('slab', .405, -.180, 8, (.280, .100, .055), (.42, .30, .17)), ('slab', .400, -.180, 8, (.080, .055, .0555), (.80, .79, .76)))


def in_tub(x, y, z=.0024):
    a = np.radians(YAW)
    return [TUB[0]+np.cos(a)*x-np.sin(a)*y, TUB[1]+np.sin(a)*x+np.cos(a)*y, TOP+.0002+z]


def lying(turn):
    a = np.radians(turn)
    z = np.array([np.cos(a), np.sin(a), 0])
    return mat_quat(np.column_stack([[0, 0, 1], np.cross(z, [0, 0, 1]), z])).tolist()    # on its side, its cap looks to `turn`


scene = dict(
    title='Take the pump bottle out of the white box and stand it on the table', task='pump_bottle_out', exposure=.4, then=dict(seconds=1., move=(0, 0, .03)), arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0164, full=True, points=.005))),
    objects=[
        dict(name='room', model=('white_grey_room', dict(things=THINGS, heaps=((.345, -.005, 20, .085, .065, .018),))), at=[0, 0, TOP]),
        dict(name='far', model='far_things', at=[0, 0, TOP]),
        dict(name='tub', model='clear_tub', at=[*TUB, TOP+.0002], yaw=YAW, **loose('plastic', .33)),
        dict(name='lid', model='box_lid', at=[*LID, TOP+.0002+.1162], yaw=LYAW, **loose('plastic', .16)),
        dict(name='yeti', model='yeti', at=in_tub(.1385, .026, .0024+.0440), quat=lying(YAW+180), **loose('metal', .62)),
        dict(name='pump', model='flat_pump_bottle', at=in_tub(-.0855, -.0485), yaw=98, **loose('plastic', .22)),
        dict(name='spray', model='board_spray', at=[.6623, .2457, TOP]),
        dict(name='cup', model=('paper_cup', dict(r=.0437, foot=.0264, height=.1133, twigs=True)), at=[.5188, .1957, TOP+.0002], yaw=40, **loose('paper', .012)),
        dict(name='far_cup', model=('paper_cup', dict(r=.0437, foot=.0264, height=.1133, twigs=True)), at=[.9624, .3728, TOP+.0002]),
        dict(name='cup_lid', model='cup_lid', at=[.426, .185, TOP]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('pump_bottle_out'),
)


def success(r):
    (_, o), (R, t) = r.frame('pump'), r.frame('tub')
    x, y = (R.T @ (o-t))[:2]
    return dict(bottle_out=abs(x) > .168+.030 or abs(y) > .099+.030, bottle_on_table=abs(o[2]-TOP) < .005 and r.tilt('pump') < 5, put_down=r.falls('pump') < .9,
                still=max(r.speed(n, last=.4) for n in ('pump', 'tub')) < .03, tub_stands=r.tilt('tub') < 30 and abs(t[2]-TOP) < .06 and np.linalg.norm(t[:2]-r.frame('tub', 0)[1][:2]) < .06,
                hand_away=np.linalg.norm(r.points('pump')-r.frame('hand')[1], axis=1).min() > .06)
