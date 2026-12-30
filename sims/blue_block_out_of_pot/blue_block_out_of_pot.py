"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-10/Tue_Oct_10_09%3A55%3A48_2023/recordings/MP4/20521388.mp4 | 0–2.37 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the blue flower-shaped block out of the cream pot and stand it on the table. Recording: DROID RAIL+d027f2ae+2023-10-10-09h-55m-48s (10.0 s; a person teleoperates a Franka, CC-BY 4.0).

The open jaws go down into the pot, 17 mm above its floor, take the standing block across two pairs of lobes (6.2 s, 37 mm), lift it 12 cm, carry it 22 cm towards the arm and stand it down on the bare table (9.0 s).
Measured by outlines in both room cameras, all things and small corrections of the cameras fitted together (1.1 px on average; the corrected poses are in the .npz): places, sizes, the desk's height, slope and corners.
The block in the pot was measured in the wrist picture, its end place in the room cameras. The orange cloth lies about where it lay; the desk's corners are taken from the recordings minutes later.
Guesses: weights, wall thickness, the cardboard's print, the desk's legs and what stands in the room, which is only roughly alike. Not there: what lies on the arm's table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

DESK = -0.0343

scene = dict(
    title='Take the blue block out of the cream pot and put it on the table', task='blue_block_out_of_pot', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.037, full=True, points=.005))),
    objects=[
        dict(name='block', model='flower_block', at=[0.6801, -0.1680, DESK+0.0042], yaw=0.0, **loose('wood', 0.035)),
        dict(name='pot', model='cream_pot', at=[0.6963, -0.1527, DESK+0.0002], yaw=118.0, **loose('plastic', 0.1)),
        dict(name='corn', model='corn_tin', at=[0.4939, -0.0091, DESK+0.0002], yaw=160.0, **loose('metal', 0.05)),
        dict(name='cake', model='cupcake', at=[0.4652, -0.2225, DESK+0.0002], **loose('plastic', 0.04)),
        dict(name='shaker', model=('salt_shaker', dict(foot=.0345, top=.0288, body=.0525, height=.0778, cap=.0128)), at=[0.6130, 0.2324, DESK+0.0002], yaw=95.5, **loose('glaze', 0.12)),
        dict(name='cloth', model=('orange_cloth', dict(corners=((.0777, .0607), (-.0741, .0878), (-.0738, -.0711), (.0715, -.0763)), thick=.012)), at=[.4990, .2110, DESK+.0002]),
        dict(name='desk', model=('cherry_desk', dict(size=(.345, .600), ground=-0.808, pale=True)), at=[0.439, -0.283, DESK], yaw=3.2),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .150))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('blue_block_out_of_pot'),
)


def success(r):
    b, q, pot = r.points('block'), r.frame('block')[1], r.frame('pot')[1]
    return dict(out_of_the_pot=np.linalg.norm(b[:, :2]-pot[:2], axis=1).min() > .075, on_the_table=abs(r.points('block')[:, 2].min()-DESK) < .004 and settled(r, 'block'), pot_stands=r.tilt('pot') < 30 and np.linalg.norm(pot-r.frame('pot', 0)[1]) < .08,
                put_down=r.falls('block') < 1.3, still=r.speed('block') < .05, let_go=np.linalg.norm(b-r.frame('hand')[1], axis=1).min() > .02)
