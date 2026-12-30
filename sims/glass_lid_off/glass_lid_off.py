"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-10/Mon_Jul_10_19%3A39%3A24_2023/recordings/MP4/23404442.mp4 | 0–6.67 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the glass lid off the pot and lay it on the stove. Recording: DROID IRIS+226b9f35+2023-07-10-19h-39m-24s (28.3 s; a person teleoperates a Franka, CC-BY 4.0;
its text: "Move lid on or off of container"; the recording four minutes later, 19h-43m-13s, says "Remove the glass lid from the pot on the stove").

The hand comes from above, one finger on each side of the lid's steel bow (jaws shut 9.4 to 10.0 s, 14 mm between them), lifts the lid (from 10.7 s), carries it 29 cm towards the arm's side of
the stove and lays it on the black enamel, its edge on the front right coil (24.5 s); jaws open 25.0 to 26 s, hand up and away.
Measured in both room cameras, which fit the arm to 1.4 px: the stove by three of its coils and the maker's name (1 to 3 px, the name 6), the pot by its rim after the lid is off (r 111 mm, 1 to 2 px)
and its two ears, the lid by the two bolts of the bow (1 to 3 px); its rim lies up to 7 px off in camera 1. Pot and lid then moved 3.6 mm as camera overlays --lag says. In the video the lid
ends with its middle at (.507, .048), here at (.508, .042). The pot stands on the coil, the lid's inner ring is 13 mm deep: both from the heights at which the lid lies on the pot and on the enamel.
Guesses: masses (pot .95 kg, lid .42 kg), friction of steel, the things on the counters, the tools in the holder (one lump; in the video other ones), the room behind the cameras.
The glass is drawn solid."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import MU

UP = .0016                                                # the arm's cart stood 2 mm lower than when the stove was measured first
COIL = -.0094+UP                                          # top of the front left coil

scene = dict(
    title='Take the glass lid off the pot and lay it on the stove beside it', task='glass_lid_off', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0142, full=True))),
    objects=[
        dict(name='pot', model='copper_pot', at=[.5380, .3300, COIL+.0002], yaw=81.6, mass=.95, friction=MU['metal']),
        dict(name='lid', model='strap_lid', at=[.5354, .3285, COIL+.0002+.1239+.0002], yaw=-65.7, mass=.42, friction=MU['metal']),
        dict(name='kitchen', model='copper_stove', at=[.3431, .1152, UP], yaw=-1.77),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('glass_lid_off'),
)


def success(r):
    lid, a, b = r.points('lid'), r.frame('lid')[1], r.frame('pot')[1]
    x, y = r.local(a[None], 'kitchen')[0][:2]            # from the middle of the stove's front edge
    return dict(put_down=r.falls('lid') < 1., lid_low=-.035 < lid[:, 2].min() < 0 and not 8 <= r.tilt('lid') <= 135, on_stove=0 < x < .56 and abs(y) < .38, beside_pot=np.linalg.norm((a-b)[:2]) > .20, released=np.linalg.norm(lid-r.frame('hand')[1], axis=1).min() > .03,
                pot_stands=r.tilt('pot') < 30 and np.linalg.norm(b-r.frame('pot', 0)[1]) < .06, still=r.speed('lid') < .03, moved_mm=1e3*np.linalg.norm(a-r.frame('lid', 0)[1]))
