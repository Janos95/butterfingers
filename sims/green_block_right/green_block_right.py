"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-09-29/Fri_Sep_29_20%3A17%3A49_2023/recordings/MP4/20521388.mp4 | 0–1.75 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Move a green eight-sided block over a red desk to its corner on the arm's right. Recording: DROID RAIL+d027f2ae+2023-09-29-20h-17m-49s (a person teleoperates a Franka, CC-BY 4.0).

The jaws take the standing block across two flats, lift it 10 cm, carry it 19 cm to the right past the yellow peg, stand it down before the grey one and open.
Measured: desk (height to 1 mm, place, size, the cardboard behind it), block (37 mm across its flats, 39 high), pegs, tub, first and last place of the block from outlines in both room cameras, the wrist
picture and the fingertips, fitted together with small corrections of the cameras (.6 px on average; the corrected poses are in the .npz).
Guesses: weights (wood), the cardboard's print (as bars), the desk's legs, the room (roughly), what lies on the arm's table (left out).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DESK, YAW = (.3967, -.2911, -.0448), 1.25
Z = DESK[2]
GOAL = .5498, -.2304                                    # where the block stands at the end of the video
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0370, full=True, points=.005)))

scene = dict(
    title='Stand the green block down next to the grey peg, on the side of the robot arm', task='green_block_right', exposure=.4, arm=HAND,
    objects=[
        dict(name='block', model='octagonal_block', at=[.5443, -.0443, Z+.0001], yaw=-104.3, **loose('wood', .030)),
        dict(name='yellow', model='rail_peg', at=[.6138, -.0994, Z+.0001], **loose('wood', .024)),
        dict(name='grey', model=('rail_peg', dict(r=.0178, height=.0639, rgb=(.20, .215, .23))), at=[.6471, -.2142, Z+.0001], **loose('wood', .042)),
        dict(name='tub', model=('amber_tub', dict(r=.0425, foot=.0395, height=.0381)), at=[.5695, .0888, Z+.0001], **loose('plastic', .02)),
        dict(name='desk', model=('cherry_desk', dict(size=(.338, .600), ground=-.797, card=.170, plank=(.365, .510, .045), pale=True)), at=[*DESK], yaw=YAW),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .107))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('green_block_right'),
)


def success(r):
    (_, q), g = r.frame('block'), r.frame('grey')[1]
    return dict(before_the_grey_peg=abs(q[1]-g[1]) < .05 and .035 < g[0]-q[0] < .16, on_the_desk=abs(q[2]-Z) < .004, upright=r.tilt('block') < 5, put_down=r.falls('block') < 1., still=r.speed('block') < .05,
                pegs_stand=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('yellow', 'grey')),
                let_go=np.linalg.norm(r.points('block')-r.frame('hand')[1], axis=1).min() > .02, goal_mm=1e3*np.hypot(q[0]-GOAL[0], q[1]-GOAL[1]))
