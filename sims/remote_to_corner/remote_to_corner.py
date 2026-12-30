"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-31/Tue_Oct_31_16%3A19%3A55_2023/recordings/MP4/28451778.mp4 | 0–4.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the black remote control and lay it down beside the spoon, along the edge of the black table. Recording: DROID TRI+52ca9b6a+2023-10-31-16h-19m-55s (18 s, a person teleoperates a Franka, CC-BY 4.0).

The jaws take the remote across (6.5 s, 46 mm), lift it over the letter tiles, the marker and the banana pouch (8 to 11 s) and lay it down between the spoon and the edge (15.3 s).
Measured in both room cameras (refit.json): the table's corners (55 x 55 cm, 2 to 4 mm), the remote's ends, spoon, marker, pouch and cup, 22 letter tiles. The remote lies 7 mm further to the arm's left than
the clicks say, by the place of the jaws when they shut (black on black, its long edge is hard to see); there 33 of 37 places within 6 mm pass.
Guesses: all weights (remote 120 g, spoon 55 g, pouch with tiles 300 g), the remote's keys, the lower side of the table, what stands behind the cameras. The letter tiles do not move. The cup is plain, the real one has dots.
The rule: the remote lies flat on the table, 8 cm or less from the edge beside the spoon, turned less than 25 degrees out of the edge's line, less than 5 cm from the spoon, and nothing else was pushed by 3 cm.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW, MIDDLE = .0440, -18.3, (.4890, .0730)          # the table's top, its turn, its middle
TILES = ((' ', .4632, .1556, 25), ('V', .4594, .1223, 90), ('I', .4553, .0997, 100), ('O', .4460, .0692, 95), ('L', .4446, .0487, 75), ('J', .4115, .0225, 80), ('T', .4230, .0040, 100), ('U', .3720, -.0373, 60), ('E', .3984, -.0453, 70), ('E', .4213, -.0378, 55), ('E', .4213, -.0614, 110),
         ('Y', .3376, -.0508, 95), ('N', .3363, -.0293, 100), ('L', .3309, -.0059, 95), ('T', .3060, .0245, 100), ('D', .3110, .0030, 120), ('F', .3085, -.0185, 95), ('N', .4860, .0060, 110), ('S', .4950, .0230, 60), ('O', .5060, .0320, 100), ('O', .4870, -.0220, 60), (' ', .5116, -.0729, 50))


def here(x, y):
    a, d = np.radians(YAW), np.array([x, y])-MIDDLE
    return float(np.cos(a)*d[0]+np.sin(a)*d[1]), float(np.cos(a)*d[1]-np.sin(a)*d[0])


scene = dict(
    title='Put the black remote control next to the spoon, along the edge of the table', task='remote_to_corner', exposure=.3,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.046, full=True, points=.005))),
    objects=[
        dict(name='room', model=('lack_room', dict(tiles=tuple((c, *here(x, y), w-YAW) for c, x, y, w in TILES))), at=[*MIDDLE, TOP], yaw=YAW),
        dict(name='remote', model='remote', at=[.4280, .2790, TOP+.0002], yaw=-5, **loose('plastic', .12)),
        dict(name='spoon', model='tablespoon', at=[.4030, -.0860, TOP+.0002], yaw=-6.5, **loose('metal', .055)),
        dict(name='marker', model='remote_red_marker', at=[.5690, .1140, TOP+.0002], yaw=80, **loose('plastic', .016)),
        dict(name='pouch', model='banana_pouch', at=[.6420, .0400, TOP+.0002], yaw=51, **loose('cloth', .30)),
        dict(name='cup', model=('paper_cup', dict(r=.0440, foot=.0300, height=.1160)), at=[.6310, -.0950, TOP+.0002], **loose('paper', .012)),
        dict(name='stand', model=('robot_stand', dict(ground=TOP-.45)), at=[0, 0, 0]),
    ],
    views=views('remote_to_corner'),
)


def success(r):
    p, turn = r.points('remote'), r.frame('remote')[0][:, 0]
    q = np.array([here(x, y) for x, y in p[:, :2]])                                    # in the table's frame: its edge beside the spoon is y = -.275
    a = np.degrees(np.arctan2(turn[1], turn[0]))-YAW
    gap = np.linalg.norm(p[:, None, :2]-r.points('spoon')[None, :, :2], axis=2).min()
    others = 'spoon', 'marker', 'pouch', 'cup'
    return dict(on_table=abs(p[:, 2].min()-TOP) < .004 and p[:, 2].max() < TOP+.026 and abs(q).max() < .275, by_the_edge=q[:, 1].min() < -.195, along_it=abs((a+90) % 180-90) < 25, next_to_spoon=gap < .05,
                others_stand=all(r.tilt(n) < 30 and np.linalg.norm(r.track(n)[-1, :2]-r.track(n)[0, :2]) < .06 for n in others),
                put_down=r.falls('remote') < 1.3, still=r.speed('remote') < .03, hand_clear=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .05, turn=a, gap_mm=1e3*gap, edge_mm=1e3*(q[:, 1].min()+.275))
