"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-12-18/Mon_Dec_18_18%3A43%3A44_2023/recordings/MP4/27432424.mp4 | 0–2.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull a kitchen drawer open by its bar handle. Recording: DROID IPRL+edf28ef3+2023-12-18-18h-43m-44s (a person teleoperates a Franka, CC-BY 4.0).

The top drawer of a white unit beside a stove. The hand hooks one open finger behind the bar (8 s) and draws the drawer out in one pull (8.6 to 10.2 s): 242 mm in the video, 235 mm here.
Of the four recordings the only one with a single pull and with room for the Franka's palm at the edge of the counter (18h-43m-01s and 18h-44m-23s have none).
Measured: unit, drawer and handle clicked in both room cameras (rays within 5 mm); the cart stands as in 18h-43m-01s, whose camera places are used. Guessed: 4 kg on ball bearings.
Other recordings in this sim: 18h-43m-01s pulls it 145 mm out (155 in its video), 18h-44m-23s 193 mm; both pass.
The Franka's path is ours, not the recorded one, which only hooked: it grips the bar of the drawer (fitting the path again would overwrite it).
"""
import numpy as np

from models.scenes.white_kitchen import Kitchen
from engine.materials import loose, slide

k = Kitchen('cutlery_drawer_open', (.4736, -.1765, .1383), 146.5)

scene = k.scene('Pull the top drawer open at least 12 cm', [
    dict(name='roll', model=('towel_roll', dict(r=.052, height=.275)), at=k.at(-.440, -.285, .0004), **loose('paper', 1.3)),
    dict(name='cloth', model='white_cloth', at=k.at(0, 0, .0003), yaw=k.turn),
], drawer=slide(4., 'bearing'), real={'unit/drawer': .242})


def success(r):
    q = r.angle('unit/drawer')
    return dict(open=q > .12, still=abs(q-r.angle('unit/drawer', -min(30, len(r.states)))) < .002, roll_stands=r.tilt('roll') < 30, pulled_mm=1e3*(q-r.angle('unit/drawer', 0)))
