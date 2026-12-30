"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-11-01/Wed_Nov__1_23%3A13%3A48_2023/recordings/MP4/27432424.mp4 | 0–3.6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a glass lid off a frying pan by its knob and lay it into a big bowl. Recording: DROID IPRL+41a1536a+2023-11-01-23h-13m-48s (a person teleoperates a Franka, CC-BY 4.0).

The way back of lid_bowl_to_skillet, filmed half a minute before it with the same cameras. A glass lid of 25 cm lies on a cast iron pan on the front left coil of the stove, a deep blue bowl with a flat plastic lid in it
stands on the counter. After one try in the air the jaws grip the black knob at 8.3 s, lift the lid at 9.2 s, carry it over the counter tilted up to 27 degrees and lay it into the bowl at 13.6 s; let go at 14.1 s it slips
level and pushes the bowl 3 cm. In the video the lid ends at (.493, .374), here 10 mm from there, the bowl 17 mm.
Measured in the two room cameras (fitted anew to the arm's outline): the kitchen's place from nine marks of the stove's panel (under 3 pixels); lid, bowl and pan from crossing rays and outlines, the knob in all three cameras (8 mm apart at
most); it is 45 mm wide where the jaws close on 45.3 mm.
Guessed: weights (lid .60 kg = 4 mm of glass, a steel band and the knob; pan 1.1 kg; bowl .34 kg), the bowl's thickness below its rim, bottles and dishes at the back only roughly. Friction from engine/materials.py. Nothing was tuned.
The saucepan behind the pan stands 11 mm nearer than in the video and is 3 mm slimmer, as our stove's panel is a little too thick there.
Not as in the video: the renderer has no glass, so the lid is dark and solid and hides what is under it.
"""
import numpy as np

from models.scenes.dark_kitchen import Kitchen
from engine.materials import loose

K = Kitchen('lid_skillet_to_bowl', (.9031, -.3377), .0453, -90.64)
BOWL, PAN = (-.6850, -.4350), (-.2185, -.3580)

# fewer corners than lid_bowl_to_skillet's (n): with lid on pan and lid in bowl at once more than 128 contacts
scene = K.scene('Take the glass lid off the frying pan and lay it level, knob up, into the big blue bowl on the counter', .0453, [
    dict(name='lid', model=('steel_knob_lid', dict(n=28)), at=K.at(*PAN, .1158), yaw=K.turn, **loose('metal', .60)),
    dict(name='bowl', model='big_bowl', at=K.at(*BOWL, .0002), yaw=K.turn, **loose('plastic', .34)),
    dict(name='pan', model=('cast_skillet', dict(n=32)), at=K.at(*PAN, .0481), yaw=K.turn+9, **loose('metal', 1.1)),
    dict(name='plastic_lid', model=('round_flat_lid', dict(r=.0980, n=20)), at=K.at(*BOWL, .0369), yaw=K.turn, **loose('plastic', .08)),
    dict(name='saucepan', model=('dark_saucepan', dict(r=.0916, body=.0875)), at=K.at(-.2380, -.1371, .0482), yaw=K.turn-30),
    dict(name='saucepan_lid', model=('dark_glass_lid', dict(r=.0880)), at=K.at(-.2380, -.1371, .0482+.0845), yaw=K.turn),
    dict(name='microwave', model=('black_microwave', dict(size=(.4706, .300, .274))), at=K.at(-.7396-.4640, -.2615-.016, .0002), yaw=K.turn+2),
    dict(name='fryer', model='fryer', at=K.at(-.515, -.045, .0002), yaw=K.turn),
    dict(name='can', model=('dark_spray_can', dict(lying=True)), at=K.at(-.6858, -.2272, .0002), yaw=K.turn+8),
    dict(name='salt', model='salt_tub', at=K.at(.523, -.25, .0002), yaw=K.turn+180),
    dict(name='bottles', model='dark_bottles', at=K.at(0, 0), yaw=K.turn),
    dict(name='dishes', model='dishes', at=K.at(0, 0, .0002), yaw=K.turn),
], exposure=.5)


def success(r):
    lid, bowl = r.points('lid'), r.track('bowl')[-1]
    off = np.linalg.norm(lid.mean(0)[:2]-bowl[:2])
    top, low = lid[:, 2].max()-bowl[2], lid[:, 2].min()-bowl[2]              # above the bowl's foot; its rim lies at .128
    return dict(in_bowl=off < .035 and .030 < low < .100, knob_up=r.tilt('lid') < 20, bowl_stands=r.tilt('bowl') < 30 and abs(bowl[2]-K.top) < .06, bowl_stays=np.linalg.norm((bowl-r.track('bowl')[0])[:2]) < .06, pan_stays=r.tilt('pan') < 30 and np.linalg.norm(r.track('pan')[-1]-r.track('pan')[0]) < .06,
                released=np.linalg.norm(lid-r.frame('hand')[1], axis=1).min() > .025, put_down=r.falls('lid') < 1., still=r.speed('lid') < .03, off_centre_mm=1e3*off, lowest_mm=1e3*low, highest_mm=1e3*top)
