"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-06/Thu_Jul__6_16%3A10%3A56_2023/recordings/MP4/23404442.mp4 | 0–5.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID IRIS+938130c4+2023-07-06-16h-10m-56s (rank 2532): beside the stove a pair of shut kitchen tongs is lifted off the counter and laid across a wooden spatula.
What happens: the jaws close round the tongs' arms at 9.0 s (29.2 mm), swing them round by about 60 degrees and let go at 14.4 s some 3 cm above the counter; they come to rest across the spatula's handle.
Measured: both room cameras fit. Ring and tip of the tongs with both cameras at start and end, the corners of the spatula's blade with both, 5 mm apart at most; steel bowl, mug and fryer by clicks in both pictures. The counter, sink, window and
cupboards are those of the sims in the same kitchen (unchanged), turned and shifted by what the cameras say. The package says "tongs to the left": they end on the spatula, so the task says that.
Guesses: all weights; the stove's front and its racks are simplified; the far end of the room is not modelled. The tongs are one stiff shut piece: they lie shut in the video too. Pans, cloth, fryer and the white spatula stand fixed.
What else the table can carry: the tongs into the steel bowl's place, tongs left or right of the spatula, the mug to either side of the spatula, the wooden spatula into the steel bowl.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP, YAW = .0040, 4.5
KITCHEN = [-.088, .772]
SPATULA, TURN = np.array([.5340, .2390]), -46.8

scene = dict(
    title='Pick up the orange-tipped tongs and lay them across the wooden spatula', task='tongs_on_spatula', exposure=.8,
    then=dict(seconds=1., move=(0, 0, 0)),
    arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0292, full=True, points=.005))),
    objects=[
        dict(name='tongs', model=('seasonings_tongs', dict(tips=(.88, .20, .045))), at=[.5134, .0104, TOP+.0003], yaw=8.2, **loose('metal', .13)),
        dict(name='spatula', model='wood_spatula', at=[*map(float, SPATULA), TOP+.0003], yaw=TURN, **loose('wood', .055)),
        dict(name='steel_bowl', model='seasonings_steel_bowl', at=[.6160, -.1732, TOP+.0384], **loose('metal', .30)),
        dict(name='mug', model='white_tall_mug', at=[.8080, .0740, TOP+.0003], yaw=-125, **loose('glaze', .36)),
        dict(name='room', model=('seasonings_counter', dict(ground=-.838-TOP, low=.008)), at=[*KITCHEN, TOP], yaw=YAW),
        dict(name='stove', model='stove_end', at=[*KITCHEN, TOP], yaw=YAW),
        dict(name='things', model='stove_side_things', at=[0, 0, TOP]),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('tongs_on_spatula'),
)


def ends(r, name, a, b, k=-1):
    R, c = r.frame(name, k)
    return (c+R @ [a, 0, 0])[:2], (c+R @ [b, 0, 0])[:2]


def crossing(r):
    """Where the middle lines of both cross, as parts of their lengths from the ring's or the handle's end."""
    (a, b), (c, d) = ends(r, 'tongs', -.127, .127), ends(r, 'spatula', -.160, .160)
    M = np.stack([b-a, c-d], 1)
    return np.linalg.solve(M, c-a) if abs(np.linalg.det(M)) > 1e-3 else np.array([9., 9.])


def success(r):
    p, (u, v) = r.points('tongs'), crossing(r)
    moved = lambda n: np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1])
    return dict(across=.10 < u < .97 and .06 < v < .98, on_top=p[:, 2].max() > TOP+.030 and r.tilt('tongs') < 12, on_counter=p[:, 2].min() < TOP+.012, put_down=r.falls('tongs') < 1.3, still=r.speed('tongs', last=.5) < .02,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03, spatula_stays=moved('spatula') < .06, others_stay=all(moved(n) < .06 and r.tilt(n) < 30 for n in ('steel_bowl', 'mug')), part_tongs=float(u), part_spatula=float(v))
