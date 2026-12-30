"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-06-15/Thu_Jun_15_12%3A48%3A45_2023/recordings/MP4/20521388.mp4 | 0–1.87 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Stand the yellow cylinder at the empty end of the table. Recording: DROID RAIL+d027f2ae+2023-06-15-12h-48m-45s (8.0 s; a person teleoperates a Franka, CC-BY 4.0).

The jaws take the standing cylinder (4.8 s, 31 mm), lift it over the green half-round block, carry it 20 cm to the arm's left and stand it down on the bare end of the desk (7.0 s).
Measured by outlines in both room cameras, all things and small corrections of the cameras fitted together (0.9 px on average; the corrected poses are in the .npz): places, sizes, the desk's height, slope and corners.
Guesses: weights, wall thickness, the cardboard's print, the desk's legs and what stands in the room, which is only roughly alike. Not there: what lies on the arm's table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DESK = -0.0068

scene = dict(
    title='Stand the yellow cylinder alone at the empty end of the table', task='yellow_cylinder_alone', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.031, full=True, points=.005))),
    objects=[
        dict(name='cylinder', model=('painted_cylinder', dict(r=0.0154, height=0.0576)), at=[0.5667, 0.0055, DESK+0.0002], **loose('wood', 0.028)),
        dict(name='octagon', model=('octagonal_block', dict(flat=.0370, height=.0365, rgb=(.01, .50, .36))), at=[0.5022, -0.0692, DESK+0.0002], yaw=12.8, **loose('wood', 0.03)),
        dict(name='red', model=('painted_cylinder', dict(r=0.0157, height=0.058, rgb=(.95, .20, .02))), at=[0.5474, -0.1455, DESK+0.0002], **loose('wood', 0.028)),
        dict(name='blue', model=('painted_block', dict(size=(.0540, .0310, .0305), rgb=(.06, .33, .78))), at=[0.6393, -0.2009, DESK+0.0002], yaw=-30.2, **loose('wood', 0.032)),
        dict(name='bar', model=('painted_block', dict(size=(.0619, .0280, .0144), rgb=(.01, .50, .36))), at=[0.6505, -0.0141, DESK+0.0002], yaw=-27.0, **loose('wood', 0.016)),
        dict(name='half', model='half_round', at=[0.4687, 0.1026, DESK+0.0002], yaw=-18.6, **loose('wood', 0.01)),
        dict(name='desk', model=('cherry_desk', dict(size=(.345, .600), ground=-0.835, card=.170, plank=(.365, .510, .045), pale=True)), at=[0.4355, -0.2821, DESK], yaw=2.21),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.058, .217))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('yellow_cylinder_alone'),
)


def success(r):
    q, others = r.frame('cylinder')[1], [r.frame(n)[1] for n in ('octagon', 'red', 'blue', 'bar', 'half')]
    return dict(at_the_empty_end=q[1] > max(p[1] for p in others)+.055, alone=min(np.linalg.norm(q[:2]-p[:2]) for p in others) > .07, on_the_table=abs(q[2]-DESK) < .004 and r.tilt('cylinder') < 5, put_down=r.falls('cylinder') < 1.3,
                still=r.speed('cylinder') < .05, half_stays=np.linalg.norm(others[-1]-r.frame('half', 0)[1]) < .06, let_go=np.linalg.norm(r.points('cylinder')-r.frame('hand')[1], axis=1).min() > .02)
