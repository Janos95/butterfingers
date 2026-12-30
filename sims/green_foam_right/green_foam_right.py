"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-11/Mon_Dec_11_18%3A10%3A13_2023/recordings/MP4/23804457.mp4 | 0–4.73 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

The small green arch-shaped foam block at the left end of the table is taken across its thickness and stood 32 cm further to the robot's right (in the outside picture, which faces the arm, to the left: so says the title, the file keeps its name). Recording: DROID
WEIRD+e604eeed+2023-12-11-18h-10m-13s, 29 s (a person teleoperates a Franka, CC-BY 4.0). Taken instead of WEIRD+f61abce9+2023-12-11-19h-12m-21s, where the arch is squeezed lengthwise by 13 mm: stiff blocks cannot do that.

The hand waits from 4 to 19 s, grips at 20 s, lets go at 27 s.
Places: one fit over all blocks of four recordings from corners clicked in both room cameras (1 to 3 px); table, room and robot: the kitchen of the cube towers (cube_tower_four), the
table's height and slope measured again. The recorded arm's outline lies on the real one, the hand 0 to 2 mm off. Stiff blocks: the real ones are foam and give by a millimetre or two.
Guesses: the weights (foam .1 kg per litre, bowls 45 g, beans in the green one 125 g). Only six things can move (engine limit), the others stand fast. Left out: a red stool with a round wooden seat at the near side of the
table, a blue chair behind it; the bowls let some light through in reality.
"""
import numpy as np

from models.scenes.foam_table import FIRST, first_places, scene as table, stays
from engine.success import settled

TOP = FIRST['top']
scene = table('green_foam_right', 'Move the small green block at least 21 cm to the left', things=first_places(('green_arch', 'blue_bowl', 'green_bowl', 'peach_arch', 'blue_ring', 'green_bridge'), orange_bowl=(.5261, -.3593)), grip=.037, **FIRST)
OTHERS = [o['name'] for o in scene['objects'] if 'mass' in o and o['name'] != 'green_arch']


def success(r):
    b, t = r.points('green_arch'), r.track('green_arch')
    return dict(block_right=t[0][1]-t[-1][1] > .21, on_table=abs(b[:, 2].min()-TOP) < .005 and settled(r, 'green_arch'), others_stay=stays(r, OTHERS), put_down=r.falls('green_arch') < 1.3,
                released=np.linalg.norm(b-r.frame('hand')[1], axis=1).min() > .03, still=r.speed('green_arch') < .03, travel_mm=1e3*np.linalg.norm(t[-1]-t[0]))
