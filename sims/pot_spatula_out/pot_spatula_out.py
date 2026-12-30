"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-05/Wed_Jul__5_14%3A01%3A42_2023/recordings/MP4/23404442.mp4 | 0–5.5 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red spatula out of the pot and lay it on the table. DROID IRIS+85a5958f+2023-07-05-14h-01m-42s, its first 22 s of 55.

The spatula leans in the pot, its handle on the rim. The jaws take the handle (16 mm), draw the blade out of the pot, turn it to the side of the table near the arm, lay it down and let go.
The Franka's path is ours, not the recorded one: along that its palm meets the pot. It stands at the side of the table instead of where the recorded arm stood, comes in almost flat
(87 degrees from upright), draws the spatula out by its handle and lets it go 12 mm above the table.
In the recording the hand then takes the lid at its bow and puts it on the pot: left out, 33 s more with a second try at the bow.
Room, pot, lid, bowl and cutlery stand as in pot_lid_to_cork. The handle's end in the pot stands 3.5 mm beside the middle of the clicks (pose fit: 36 of 37 places within 6 mm pass).
Not in the video: the blade gets thinner towards its edge (2.4 mm), a guess; an evenly thick one stays standing on its edge. Weights are guesses. Lid, mats, fork, spoon and vase are fixed."""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.1145                                             # the table's height, as in pot_lid_to_cork (a minute later, same cameras)
POT, LID = (.6275, -.0850), (.7870, -.3343)
END, WAY, ROLL = np.array([.4611, -.1683, .0736]), np.array([.1666, .0717, -.1118]), 195.   # the spatula in the pot: end of its handle, the way to its blade, how its blade is turned about it


def turned(way, roll):
    x = way/np.linalg.norm(way)
    y = np.cross([0, 0, 1], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    a = np.radians(roll)
    return np.column_stack([x, np.cos(a)*y+np.sin(a)*z, np.cos(a)*z-np.sin(a)*y])


R = turned(WAY, ROLL)
scene = dict(
    title='Take the red spatula out of the pot and lay it on the table', task='pot_spatula_out', exposure=-.4,
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0160, full=True, points=.005))),
    objects=[
        dict(name='table', model='round_cream_table', at=[.8155, -.0162, TOP]),
        dict(name='trivet', model='cork_mat', at=[*POT, TOP+.0002]),
        dict(name='pot', model=('white_pot', dict(food=((-.012, .050), (.012, .040)))), at=[*POT, TOP+.0084], yaw=-3.7, **loose('glaze', 1.9)),
        dict(name='spatula', model='lids_red_spatula', at=(END-R[:, 2]*.0062).tolist(), quat=mat_quat(R).tolist(), **loose('wood', .085)),
        dict(name='mat', model='cork_mat', at=[*LID, TOP+.0002]),
        dict(name='lid', model='white_cookware_lid', at=[*LID, TOP+.0134], yaw=13),
        dict(name='bowl', model=('white_cookware_bowl', dict(inside='broccoli')), at=[.4770, .0998, TOP+.0002], **loose('glaze', .38)),
        dict(name='cup', model='blue_paper_cup', at=[.6036, .2451, TOP+.0002], **loose('paper', .012)),
        dict(name='fork', model='white_cookware_table_fork', at=[.2990, .0070, TOP+.0002], yaw=-27),
        dict(name='spoon', model=('white_cookware_table_fork', dict(spoon=True)), at=[.2900, -.0540, TOP+.0002], yaw=-25),
        dict(name='vase', model='flower_vase', at=[.8658, .3866, TOP+.0002]),
        dict(name='room', model='round_dining_room', at=[0, 0, 0], yaw=21),
        dict(name='stand', model=('black_low_stand', dict(ground=-.865)), at=[0, 0, 0]),
    ],
    views=views('pot_spatula_out'),
)


def success(r):
    spoon, pot = r.points('spatula'), r.frame('pot')[1]
    away = np.linalg.norm(spoon[:, :2]-pot[:2], axis=1).min()
    return dict(spatula_out=away > .09, spatula_on_table=-.004 < spoon[:, 2].min()-TOP < .006 and spoon[:, 2].max()-TOP < .06, put_down=r.falls('spatula') < 1.3,
                still=max(r.speed(n, last=.4) for n in ('spatula', 'pot')) < .03, pot_stands=r.tilt('pot') < 30 and np.linalg.norm(pot-r.frame('pot', 0)[1]) < .06,
                hand_away=np.linalg.norm(spoon-r.frame('hand')[1], axis=1).min() > .05)
