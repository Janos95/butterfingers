"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-08-23/Wed_Aug_23_22%3A25%3A31_2023/recordings/MP4/25455306.mp4 | 0–6.18 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Hang the blue clip on a peg of the wooden stand. Recording: DROID PennPAL+acda9df3+2023-08-23-22h-25m-31s (26.4 s, a person teleoperates a Franka, CC-BY 4.0).

What happens: the jaws take the lying clip by the two loops of its steel spring (10.4 s, 53 mm), lift it over the stand, turn it by 44 degrees and push its open ring over a peg (18 to 20.5 s), let go and go up.
Same stand and clip as clip_on_peg (another day of the same room, another peg, another start); that sim is as it was.

Measured in both room cameras: the stand (its foot and the tips of its lower four pegs within 6 px, the upper two 10 to 17 px off), the clip lying (ring, legs), the T-shirt they lie on. The clip is moved by
(2.6, 1.5) mm, which is what the drawn hand lies beside the real one at the grip. The model is the library's towel clip with the two spring loops added; it is one stiff piece here, its jaws do not open.
Guessed: the weights (stand 450 g, clip 60 g), the spring's wire (1.2 mm radius, loops of 26 mm).
"""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

CLOTH = -.079                                            # the T-shirt's upper side
STAND, CLIP = (.6990, .0695), (.7358, -.0292)

scene = dict(
    title='Hang the blue clip on a peg of the wooden stand', task='clip_wood_peg',
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.053, full=True, points=.005))),
    work=np.load(Path(__file__).with_name('clip_wood_peg.npz'))['work'].tolist(),          # the ways to stand and tray
    objects=[
        dict(name='table', model='tshirt_table', at=[0, 0, CLOTH-.0015]),
        dict(name='rack', model='peg_stand', at=[*STAND, CLOTH+.0002], **loose('wood', .45)),
        dict(name='clip', model='blue_spring_clip', at=[*CLIP, CLOTH+.0002], yaw=187.4, **loose('plastic', .06)),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('clip_wood_peg'),
)


def success(r):
    c, k, clip = r.frame('clip')[1], r.frame('rack')[1], r.points('clip')
    d = np.linalg.norm(clip.mean(0)[:2]-k[:2])
    return dict(hangs=clip[:, 2].min() > k[2]+.02 and d < .10, put_down=r.falls('clip') < 1.3, calm=r.speed('clip', last=.5) < .35, rack_stands=r.tilt('rack') < 30, rack_stays=np.linalg.norm(r.track('rack')[-1]-r.track('rack')[0]) < .06,
                released=np.linalg.norm(clip-r.frame('hand')[1], axis=1).min() > .03, falls=r.falls('clip'), low_mm=1e3*(clip[:, 2].min()-k[2]), from_pole_mm=1e3*d)
