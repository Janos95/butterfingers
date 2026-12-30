"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-03/Tue_Oct__3_10%3A10%3A55_2023/recordings/MP4/20521388.mp4 | 0–1.93 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the white salt shaker into the steel bowl. Recording: DROID RAIL+d027f2ae+2023-10-03-10h-10m-55s (8.2 s; a person teleoperates a Franka, CC-BY 4.0).

The hand comes down leaning by 35 degrees, takes the shaker by its round steel cap (jaws shut 4.1 s, 30 mm), lifts it 10 cm, carries it 20 cm over the bowl and lets it go standing on the bowl's floor (6.9 s).
Measured in both room cameras: the shaker's square foot, its shoulder and cap (corners within 1 px), bowl, turquoise cup and fruit tin by their outlines (within 1 to 2 px), the desk's edges.
The room cameras of this recording were 7 mm apart at the desk; the poses fitted for a recording six minutes later (10h-16m-46s) lay 1 to 4 mm apart and were nudged by 1 mm and .2 degrees so that ten clicked
points agree (kept in refit.json of the recording). The desk is taken as level; its points lie between -10 mm (near the arm) and 0 (behind the bowl).
Guesses: weights (shaker 120 g half full, bowl 150 g), the bowl's wall, the clamps and what stands in the room, which is only roughly alike. Not there: the cables, the emergency button and the loose metal parts on the arm's table."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

DESK = -.0032

scene = dict(
    title='Put the white salt shaker into the steel bowl', task='salt_in_steel_bowl', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.030, full=True, points=.005))),
    objects=[
        dict(name='desk', model=('cherry_desk', dict(size=(.355, .615), pale=True)), at=[.4220, -.3250, DESK], yaw=4.),
        dict(name='shaker', model='salt_shaker', at=[.4950, .0300, DESK+.0002], yaw=9.5, **loose('glaze', .12)),
        dict(name='bowl', model='deep_steel_bowl', at=[.6631, .1379, DESK+.0002], **loose('metal', .15)),
        dict(name='cup', model=('tripod_tumbler', dict(rim=.0249, foot=.0187, height=.0670, rgb=(.18, .78, .70))), at=[.6799, -.0866, DESK+.0002], **loose('plastic', .03)),
        dict(name='tin', model='fruit_tin', at=[.6671, -.2453, DESK+.0002], yaw=150, **loose('metal', .05)),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    then=dict(seconds=1., move=(0, 0, 0)),
    views=views('salt_in_steel_bowl'),
)


def success(r):
    s = r.points('shaker', 'bowl')                       # in the bowl's frame: floor 1.4 mm, rim 48.5 mm high, 58 mm from the middle
    bowl, start = r.frame('bowl')[1], r.frame('bowl', 0)[1]
    foot = s[s[:, 2] < s[:, 2].min()+.004]
    return dict(in_bowl=np.linalg.norm(foot[:, :2], axis=1).max() < .056 and .0005 < s[:, 2].min() < .012, bowl_stands=r.tilt('bowl') < 30 and np.linalg.norm(bowl-start) < .06, put_down=r.falls('shaker') < 1.,
                released=np.linalg.norm(r.points('shaker')-r.frame('hand')[1], axis=1).min() > .03, still=r.speed('shaker') < .03)
