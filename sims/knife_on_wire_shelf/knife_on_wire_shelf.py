"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-11/Mon_Dec_11_11%3A36%3A27_2023/recordings/MP4/28451778.mp4 | 0–2.867 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the green knife from the pot holder and lay it on the wire shelf. Recording: DROID TRI+52ca9b6a+2023-12-11-11h-36m-27s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The jaws close on the handle (4.9 s, 12 mm), lift the knife 30 cm, tip it over by 55 degrees on the way and push it over the shelf's front edge; 9.2 s: it falls 2 cm on the wires and lies along the shelf.
Measured with both room cameras: knife (18 cm, along 7 points), pot holder, shelf's edge, dial and front ends of the consoles (.1 to 4 mm apart); from one camera and the shelf's height: orange knife, salt, bottles, cartons.
The machines are those of dryer_right_key, 4 days later, the arm stands 8 cm lower and further left.
The height of the dryer's top, which the cameras give between 56 and 66 mm, is set (61) so that the open jaws touch the pot holder at 4.6 s as in the video.
Guesses: thickness of the knife's handle and of the pot holder (10 and 8.5 mm, stiff), weights, the room beside the machines. The basket with its bottles is one fixed piece, it stands within 3 cm; its handles are left out.
"""
import numpy as np

from models.scenes.press_and_knife import KNIFE, SHELF, knife_scene

TOP = KNIFE.at[2]+SHELF
scene = knife_scene('knife_on_wire_shelf', 'Put the green knife on the wire shelf')


def success(r):
    v = r.points('knife')
    others = max(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) for n in ('salt', 'sweet'))
    return dict(on_the_shelf=v[:, 2].min() > TOP-.012 and v[:, 2].max() < TOP+.05 and v[:, 0].mean() > KNIFE.at[0]+.745, put_down=r.falls('knife') < 1.3, still=r.speed('knife') < .05,
                others_stay=others < .06 and all(r.tilt(n) < 30 for n in ('salt', 'sweet')), let_go=np.linalg.norm(v-r.frame('hand')[1], axis=1).min() > .02)
