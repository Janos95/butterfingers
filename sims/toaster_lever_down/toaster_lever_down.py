"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-12-18/Mon_Dec_18_19%3A06%3A24_2023/recordings/MP4/27432424.mp4 | 0–3.85 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the lever of a toaster down. Recording: DROID IPRL+edf28ef3+2023-12-18-19h-06m-24s (a person teleoperates a Franka, CC-BY 4.0).

A black two-slice toaster on the marble top of a white drawer unit. The hand shuts, sets both fingertips on the lever in the steel front (9.4 s) and presses it down 66 mm in two goes
(9.4 to 10.8 s, 11.1 to 12.2 s), then goes away sideways.
Measured: toaster, lever and unit clicked in both room cameras; moved 4 mm within that error because the fingertips cannot have been inside the steel front (overlap 1.3 -> .5 mm).
The lever's travel is 69 mm (measured 66). Guessed: the lever holds against 7 N and stays where it is left; the real one is on a spring and latches at the bottom, so here a
lever left half way stays half way, there it would come back up. The rule asks for the lowest 14 mm."""
import numpy as np

from models.scenes.white_kitchen import Kitchen
from engine.materials import loose, slide

k = Kitchen('toaster_lever_down', (.3606, .0010, .1374), 146.57, flask=False)

scene = k.scene("Push the toaster's black lever down", [
    dict(name='toaster', model='black_toaster', at=k.at(-.1545, -.2837, .0002), yaw=k.turn+14, joints={'lever': dict(slide(.06), friction=7.)}),
    dict(name='roll', model=('towel_roll', dict(r=.052, height=.275)), at=k.at(-.300, -1.300, .0004), **loose('paper', 1.3)),
], real={'toaster/lever': .066})


def success(r):
    q = r.angle('toaster/lever')
    return dict(down=q > .055, stays=abs(q-r.angle('toaster/lever', -min(50, len(r.states)))) < .001, lowered_mm=1e3*q)
