"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-11/Tue_Jul_11_22%3A02%3A40_2023/recordings/MP4/23404442.mp4 | 0–4.67 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the glass lid with the blue handle over the white plate on the stove (another white disc lies on the counter in front). Recording: DROID IRIS+226b9f35+2023-07-11-22h-02m-40s (19.9 s; a person teleoperates a Franka, CC-BY 4.0).

What happens: the lid lies on the front of the stove. The hand comes from the left, sinks over the lid (6 to 8 s), shuts on its blue grip at 8.5 s, lifts it 9 cm, carries it 27 cm across the stove, sinks slowly onto the plate
(12 to 17 s) and lets go at 18 s. The lid is wider than the plate and lies on its rim; it ends 7 mm off the plate's middle here.

Measured: both rims as circles through 12 to 16 points in both room cameras, the grip by its two ends (2 to 4 mm). The lid does not lie flat on the enamel in the recording: its rim is 6 mm over it, because it stands on the stove's raised front lip; so does ours.
The kitchen is the one of `juice_carton_up` two minutes earlier, seen further left (single points, 1 to 2 cm).
Guessed: the weights (lid .62 kg, plate .42 kg), friction, the lid's arch and steel band, the scrap of garlic on the plate, which is one piece with it. The coils, pots and bottles are fixed.
The Franka path is ours (`the hand path`: the same grip bar, up, across and down): along the recorded one its jaws shut under the bar and only pushed it up. Do not run `tools.retarget`.
The bar is 16 mm thick between the jaws, the recorded jaws read 9 mm: the real bar is soft, or the real fingers bent round it.
The plate may be pushed up to 5 cm; the lid must lie within 3 cm of its middle, flat, and must have been let go."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import MU, loose

UP = .1207                                                # the stove's zero above the arm's foot
STOVE, YAW, TOP = (.4602, -.1323), -2.5, UP-.0190
LID, PLATE = (.5490, -.3960), (.6953, -.1649)

scene = dict(
    title='Put the glass lid with the blue handle over the white plate on the stove', task='glass_lid_onto_plate', exposure=0., arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0150, full=True, points=.005))),
    objects=[
        dict(name='lid', model='blue_grip_lid', at=[*LID, TOP+.0058], yaw=-43, mass=.62, friction=MU['metal']),
        dict(name='plate', model='flat_white_plate', at=[*PLATE, TOP+.0002], yaw=0, **loose('glaze', .42)),
        dict(name='kitchen', model='july_kitchen', at=[*STOVE, UP], yaw=YAW),
        dict(name='stand', model=('black_low_stand', dict(ground=round(UP-.838, 4))), at=[0, 0, 0]),
    ],
    views=views('glass_lid_onto_plate'),
)


def success(r):
    lid, plate, start, q = r.frame('lid')[1], r.frame('plate')[1], r.frame('lid', 0)[1], r.frame('plate', 0)[1]
    return dict(over_plate=np.linalg.norm((lid-plate)[:2]) < .030, flat=r.tilt('lid') < 5 and lid[2]-plate[2] < .014, was_beside=np.linalg.norm((start-plate)[:2]) > .20, plate_stands=r.tilt('plate') < 3 and np.linalg.norm(plate-q) < .05,
                put_down=r.falls('lid') < 1., still=r.speed('lid') < .03, released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, off_mm=1e3*np.linalg.norm((lid-plate)[:2]))
