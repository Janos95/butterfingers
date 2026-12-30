"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-24/Tue_Oct_24_11%3A26%3A03_2023/recordings/MP4/28451778.mp4 | about 0–4.95 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a silver lid off a pot holder and set it on a small saucepan. Recording: DROID TRI+52ca9b6a+2023-10-24-11h-26m-03s (a person teleoperates a Franka, CC-BY 4.0).

A tiled counter in the corner beside a sink. The jaws take the lid by its knob (13.6 s, 23 mm), carry it 20 cm and set it on the pan (21 s). In the recording they take it a second time to set it straight (23 s to 27 s):
that part is cut off at 21 s, the lid lies on the pan by then; `then` draws the hand away.
Measured: pan, lid, pot holder, cup, coffee maker and the sink's edge in both room cameras; the lid's place on the pan at the end. The lid's lip goes 6 mm into the pan, 3 mm of play at the rim and 7 at its lower edge (a guess: its underside is never seen).
Guessed: weights (lid 160 g, pan 550 g), the lid's underside, how firm the pot holder is (here as wood). The things in the sink are only to look at.
The rule asks for the lid within 12 mm of the pan's middle, level, at the height of a closed pan, let go.
The Franka's path is ours: its narrower pads did not hold the knob on the recorded one.
DOUBTFUL silver_lid_on_pan: start 22/32 with the lid off by 5 mm and 4 deg."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = .070                                                # tiled counter
PAN, LID = (.546, -.326), (.7425, -.4405)


scene = dict(
    title='Take the silver lid off the pot holder and put it on the small pan', task='silver_lid_on_pan', exposure=0., arm=dict(arm(), hand=('robotiq_hand', dict(grip=.023, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='white_sink_counter', at=[.463, -.0165, TOP]),
        dict(name='pan', model='small_saucepan', at=[*PAN, TOP+.0002], yaw=-78.1, **loose('metal', .55)),
        dict(name='pad', model='quilt_pad', at=[.748, -.432, TOP], yaw=3),
        dict(name='lid', model='aluminium_silver_lid', at=[*LID, TOP+.0088+.0062], **loose('metal', .16)),
        dict(name='cup', model='grill_black_cup', at=[.790, -.245, TOP+.0002], yaw=-97, **loose('plastic', .03)),
        dict(name='coffee_maker', model='white_coffee_maker', at=[.665, .140, TOP], yaw=-105),
        dict(name='carafe', model='carafe', at=[.840, -.075, TOP], yaw=-15),
        dict(name='filter', model='paper_filter', at=[.590, -.085, TOP]),
        dict(name='sink_cups', model='sink_cups', at=[.463, -.0165, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.83)), at=[0, 0, 0]),
    ],
    views=views('silver_lid_on_pan'), then=dict(seconds=1.5, move=(-.044, .017, .088)),
)


def success(r):
    lid, pan = r.frame('lid')[1], r.frame('pan')[1]
    return dict(on_pan=np.linalg.norm(lid[:2]-pan[:2]) < .012 and .055 < lid[2]-pan[2] < .062, level=r.tilt('lid') < 4, pan_stands=r.tilt('pan') < 30 and abs(pan[2]-r.frame('pan', 0)[1][2]) < .06, put_down=r.falls('lid') < 1.,
                still=max(r.speed('lid'), r.speed('pan')) < .02, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03,
                off_mm=1e3*np.linalg.norm(lid[:2]-pan[:2]), high_mm=1e3*(lid[2]-pan[2]))
