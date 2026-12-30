"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-01-04/Thu_Jan__4_10%3A36%3A46_2024/recordings/MP4/20252535.mp4 | 0–4.25 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the glass lid onto the dark saucepan on the stove.
Recording: DROID TRI+52ca9b6a+2024-01-04-10h-36m-46s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

On a white gas range in the TRI small house a glass pot lid with a steel rim and an arched steel handle lies on a black potholder between the two trays of burners; a dark-grey
saucepan stands on the front left burner, a frying pan on the back right one. The gripper takes the lid by its handle (6.7-16.0 s, measured jaw width 9 mm), lifts it, carries it to
the pan, sets it on the rim (14.5-15.8 s), lets go and is clear by 17.9 s.

Measured on 24 December: both room cameras fitted together (joint camera fit; 20252535 had been 15 degrees off, the tool for one camera found no pose), the clicked points agree to
.9 pixels. Slope (.018, .005). Rims of pan, lid (at the start and on the pan) and frying pan as rings in both pictures, 1.1 pixels; the wires of the burners at five
bends, z = .104 to 3 mm; trays, front edge, panel. The stove is turned by -15.4 degrees; before, it stood at +15, the pan was 2.7 cm too wide and 2.3 cm too high.
Lid and pan stand 4.5 and 3 mm further towards -y than in the pictures: by so much the real hand lies beside the recorded one at the grip and at the letting go (lay --lag); the wrist
pictures say the same. In the video the closing jaws drag the lid 4 mm along.
Guesses: weights (lid .32 kg, saucepan .65, frying pan .55), thickness of the potholder (from the lid's height), the room. The lid's glass is drawn solid. The towel at the oven is not there.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

GRATE_Z = .104
PAN_H = .081
PAN_XY = (.4955, .3505)
LID_XY = (.5082, .1334)
CLOTH = .0820          # top of the potholder
HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.009, full=True, points=.005)))

scene = dict(
    title='Put the lid on the saucepan',
    task='stove_lid_on_pot',
    exposure=.5,
    back=.009,                                            # the Robotiq's fingers hold the strap 7 mm above their pads; there the Franka's fingers have a gap
    arm=HAND,
    objects=[
        dict(name='lid', model='microwave_glass_lid', at=[*LID_XY, CLOTH+.0037], yaw=54.,
             **loose('metal', .32)),
        dict(name='pan', model='microwave_saucepan', at=[*PAN_XY, GRATE_Z+.0002], yaw=84.2, **loose('metal', .65)),
        dict(name='skillet', model='skillet', at=[.5969, -.0899, GRATE_Z+.0002], yaw=68.5, **loose('metal', .55)),
        dict(name='potholder', model=('potholder', dict(size=(.155, .130), thick=.0158)), at=[.4946, .1275, .0662], yaw=-6.5),
        dict(name='stove', model='white_gas_stove', at=[.2758, .1916, GRATE_Z], yaw=-15.4),
        dict(name='stand', model=('robot_stand', dict(ground=-.76)), at=[0, 0, 0]),
        dict(name='room', model='microwave_table_room', at=[0., 0., 0.]),
    ],
    views=views('stove_lid_on_pot'),
)


def success(r):
    lid = r.points('lid')
    pan = r.points('pan')
    lc, pc = lid.mean(0), r.frame('pan')[1]
    horiz = float(np.hypot(*(lc[:2] - pc[:2])))
    lid_low = float(lid[:, 2].min()) - (GRATE_Z + PAN_H)
    hand = float(np.linalg.norm(lid - r.frame('hand')[1], axis=1).min())
    return dict(
        put_down=r.falls('lid') < 1.,
        lid_on_pan=horiz < .030 and -.012 < lid_low < .014 and r.tilt('lid') < 14,
        pan_upright=r.tilt('pan') < 30 and -.005 < float(pan[:, 2].min()) - GRATE_Z < .008,
        hand_clear=hand > .05,
        still=max(r.speed('lid'), r.speed('pan')) < .03,
        horiz_mm=1e3 * horiz,
        lid_over_rim_mm=1e3 * lid_low,
    )
