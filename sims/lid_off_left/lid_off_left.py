"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2024-01-01/Mon_Jan__1_17%3A57%3A27_2024/recordings/MP4/27432424.mp4 | 0–2.483 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift the glass lid off a pot and lay it on a towel. Recording: DROID IPRL+edf28ef3+2024-01-01-17h-57m-27s (a person teleoperates a Franka, CC-BY 4.0).

A steel pot with a glass lid stands to the left of a folded blue towel, near the edge of a round black table. Jaws close on the bow handle at
4.3 to 5.2 s, the lid rises at about 5.6 s, lies on the towel at about 9.3 s and is let go at 9.5 to 10.3 s.
Measured in the two room cameras: the table's edge and the lid's band as circles (half of the edge points within 1.5 px), the towel's corners and the other things by rays onto the table, 1 to 3 cm apart for the
roll and the flask at the far side. The lid's band is a circle of 25.1 cm, 11.3 to 11.8 cm above the table; the handle is a strap 16 mm wide.
Guessed: weights (pot 1.5 kg, lid 0.68 kg = 4 mm of glass, a steel band and the handle), the pot's inside, the room behind the cameras. Friction from engine/materials.py. Nothing was tuned.
Not as in the video: the lid is pale, solid and hides the pot's inside; the towel is flat and stiff, the real one has soft folds.
"""
import numpy as np

from models.scenes.dining_table import Table
from engine.materials import MU

T = Table('lid_off_left', (.7736, .0737), -.0573, -22)
POT, TOWEL = (.4608, .1978), ((.763, -.293), (.671, .093), (.379, .051), (.475, -.373))

scene = T.scene('Take the white lid off the pot and lay it on the blue towel', .0162, [
    dict(name='pot', model='steel_pot', at=T.at(*POT, .0002), yaw=21, mass=1.5, friction=MU['metal']),
    dict(name='lid', model='glass_lid', at=T.at(*POT, .1115), yaw=-77, mass=.68, friction=MU['metal']),
    dict(name='towel', model=('flat_towel', dict(corners=TOWEL)), at=T.at(0, 0)),
    dict(name='roll', model='towel_roll', at=T.at(1.025, -.046, .0002), mass=.75, friction=MU['metal']),
    dict(name='flask', model='steel_flask', at=T.at(1.03, -.238, .0002), mass=.55, friction=MU['metal']),
    dict(name='basket', model='white_basket', at=T.at(1.128, .223, .0002), yaw=-52, mass=.18, friction=MU['plastic']),
])


def success(r):
    """The lid lies on the towel, either way up, let go, the pot where it was."""
    c, lid, pot = np.array(TOWEL), r.frame('lid')[1], r.track('pot')
    e = np.roll(c, -1, 0)-c
    inside = min((e[:, 0]*(lid[1]-c[:, 1])-e[:, 1]*(lid[0]-c[:, 0]))/np.hypot(*e.T))                     # of the lid's middle, from the towel's nearest edge
    return dict(on_towel=inside > .05 and .001 < r.points('lid')[:, 2].min()-T.top < .015, lies_flat=not 4 <= r.tilt('lid') <= 135, pot_stays=np.linalg.norm(pot[-1]-pot[0]) < .06 and r.tilt('pot') < 30,
                released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .025, still=r.speed('lid') < .02, laid_down=r.falls('lid') < 1.,
                others_stand=all(r.tilt(n) < 30 for n in ('roll', 'flask', 'basket')), inside_mm=1e3*inside, lid_moved_mm=1e3*np.linalg.norm((r.track('lid')[-1]-r.track('lid')[0])[:2]))
