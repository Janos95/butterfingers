"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2024-01-02/Tue_Jan__2_11%3A54%3A48_2024/recordings/MP4/27432424.mp4 | 0–3.567 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the lid off a steel flask by its loop and set it down on the towel. Recording: DROID IPRL+edf28ef3+2024-01-02-11h-54m-48s (a person teleoperates a Franka, CC-BY 4.0).

A dark steel flask stands on a folded light blue towel at the edge of a round black table, its black lid lying loosely in the mouth (never turned, no thread at work). The jaws come down on both sides of the lid's
loop and close at 7.1 to 8.0 s (21 mm), the lid rises straight up 7 cm, is carried round to the arm's side of the flask, comes down 15 cm beside it and is let go at 13.0 to 13.8 s about 25 mm above the towel, as in
the video, where it drops, stays upright and moves 2 cm. The flask stays where it is.
Measured in the two room cameras: the flask's mouth and foot as circles (both within 1 px: 75 mm outside, 209 mm high), the lid from its outline while it hangs in the air (6.9 to 10 s), the towel's corners, mug, pans, basket and
crock by crossing rays, the table from its edge, the window sill for the turn of the room. The flask is moved 5 mm from its circles, across the loop, to the middle of the closed jaws: the real one did not shift when they closed;
the wrist camera says the same. Guessed: weights (flask .42 kg, lid .13 kg), the plug's play in the mouth (2 mm), the insides, the room behind the cameras. Friction from engine/materials.py. Nothing was tuned.
Not as in the video: glass lids are pale and solid, the towel is flat and stiff, the real one has soft folds and the flask's foot sinks in; its tag hangs at the hem's other end.
Two more recordings of the same day, flask and lid put where their jaws close: 11h-57m-04s passes, 11h-55m-48s sets the lid down on the towel too but ends one second after the jaws open, the hand still over the loop (released).
"""
import numpy as np

from models.scenes.dining_table import Table
from engine.materials import loose

T = Table('flask_lid_off', (.808, 0.), -.1375, 9, day=3.)
FLASK, TOWEL, THICK = (.5705, -.0487), ((.369, .021), (.539, -.357), (.840, -.239), (.664, .158)), .0070
FOOT = THICK+.0002

scene = T.scene('Take the lid off the black flask and set it upright on the blue towel', .021, [
    dict(name='flask', model='flask', at=T.at(*FLASK, FOOT), **loose('metal', .42)),
    dict(name='lid', model='flask_lid', at=T.at(*FLASK, FOOT+.2092), yaw=-47.5, **loose('plastic', .13)),
    dict(name='towel', model=('flat_towel', dict(corners=TOWEL, thick=THICK)), at=T.at(0, 0)),
    dict(name='mug', model='grey_cup', at=T.at(.985, -.062, .0002), yaw=-60, **loose('glaze', .33)),
    dict(name='basket', model='white_basket', at=T.at(1.100, .150, .0002), yaw=60, **loose('plastic', .18)),
    dict(name='skillet', model='covered_skillet', at=T.at(.779, .378, .0002), yaw=-142),
    dict(name='crock', model='spoon_crock', at=T.at(.884, .206, .0002)),
    dict(name='bowl', model='cereal_bowl', at=T.at(1.022, .336, .0002)),
    dict(name='pot', model='saute_pot', at=T.at(1.168, -.157, .0002), yaw=60),
])
scene['arm']['hand'] = ('robotiq_hand', dict(grip=.021, full=True, points=.005))


def success(r):
    c, lid, flask = np.array(TOWEL), r.frame('lid')[1], r.track('flask')
    e = np.roll(c, -1, 0)-c
    inside = min((e[:, 0]*(lid[1]-c[:, 1])-e[:, 1]*(lid[0]-c[:, 0]))/np.hypot(*e.T))                     # of the lid's middle, from the towel's nearest edge
    return dict(on_towel=inside > .02 and .012 < lid[2]-T.top-THICK < .026, upright=r.tilt('lid') < 10, beside_flask=np.linalg.norm(lid[:2]-r.frame('flask')[1][:2]) > .08,
                flask_stands=np.linalg.norm(flask[-1]-flask[0]) < .06 and r.tilt('flask') < 30, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .04, put_down=r.falls('lid') < 1., still=r.speed('lid') < .02,
                inside_mm=1e3*inside, lid_x=lid[0], lid_y=lid[1], flask_moved_mm=1e3*np.linalg.norm(flask[-1]-flask[0]))
