"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-08-15/Tue_Aug_15_23%3A30%3A58_2023/recordings/MP4/23897859.mp4 | 0–4.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the white lid by its round button and put it on the clear box with the yellow snacks. Recording: DROID ILIAD+50aee79f+2023-08-15-23h-30m-58s, its first 19.6 s of 24 (a person teleoperates a Franka, CC-BY 4.0).

A grey dining table with three oak chairs. The hand feels its way to the lid (5 to 12 s), closes on its round button (12.7 to 13.2 s, 49 mm), carries it over the box and lets go on its rim (18 to 18.8 s).
Left out: after that the shut hand comes back and presses the button (21 s), which clamps the lid; here the lid lies loose on the rim, its plug 9 mm narrower than the opening on each side.
Cameras: both room cameras fitted to the arm's outline (FINE .64 and .66). Measured: table -.030 m (feet of box, tin and jar from both, within 1 cm), its four edges, box 135 x 87 mm at the foot and 150 x 102 at the rim, lid 164 x 108 mm
from the wrist picture, which it fits within 3 px at the start; box and lid heights (155, 45 mm) from both cameras and from how much higher the hand lets go than it grips (131 mm). The box was moved 6 mm, within the error, to where the lid is let go.
Loose: box with snacks (one piece), lid, tea box, tin. Fixed: towel, spoon jar, tissues. Guessed: weights, the lid's underside, the walls' distance, the room behind the arm."""
import numpy as np

from models.scenes.slate_kitchen import grey_scene

scene = grey_scene('pop_lid_on_snack_box', 'Put the white lid on the clear box with the yellow snacks')


def success(r):
    box, lid = r.frame('box')[1], r.frame('lid')[1]
    return dict(on_box=np.hypot(*(lid-box)[:2]) < .014 and .125 < lid[2]-box[2] < .140, put_down=r.falls('lid') < 1.3, flat=r.tilt('lid') < 4, box_stands=r.tilt('box') < 30, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, off_mm=1e3*np.hypot(*(lid-box)[:2]), up_mm=1e3*(lid[2]-box[2]), falls_m_s=r.falls('lid'))
