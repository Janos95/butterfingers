"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-05-07/Sun_May__7_16%3A28%3A49_2023/recordings/MP4/23897859.mp4 | 0–3.32 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A steel butter knife is taken out of a mint green mug and laid into a wooden cutlery tray. DROID ILIAD+sbd7d2c6+2023-05-07-16h-28m-49s, 13 s (CC-BY 4.0), the recorded path unedited.

At 5.9 s the jaws close on the flat of the handle (14 mm), draw the knife out of the mug, tip it over on the way and let it go at 12 s, 4 cm over the floor of the tray's large cell, where it lies beside a brown spoon.
Measured with both room cameras (rays within 0.1 to 4 mm): the tray's four corners and its walls, the crate under it, the mug's rim and foot as circles, the pot, the marker, the knife's upper end and where it crosses the mug's rim.
The knife: 14 mm wide by the jaws, 23 cm long by the picture in the tray; its tip in the mug is not seen and is set where the knife finds its rest.
Guesses: weights, friction as in the table, thickness of the handle (8 mm), the crate's inside, the room. The cutlery that lies in the tray is one piece with it. Left out: the red tape that holds the crate, the green tape, the sofa's things.
The rule: the knife lies flat, wholly between the tray's outer walls and below their upper edge, carried and put down by the hand, the mug upright and within 5 cm of its place, all still, the hand off it."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0590
MUG = .4775, .1055
TRAY, YAW, SIZE, UNDER = (.7473, -.1834), 35.83, (.436, .310, .0520), .0449


scene = dict(
    title='Take the red-handled butter knife out of the green mug and lay it in the wooden cutlery tray', task='butter_knife_mug_to_tray', exposure=1.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))),
    objects=[
        dict(name='lab', model=('oak_lab', dict(table=(.26, 1.60, -.28, .605), wood=False, sofa=.70)), at=[0, 0, TOP]),
        dict(name='table', model='cork_table', at=[.2600, -.1000, TOP], yaw=-8.5),
        dict(name='knife', model=('steel_butter_knife', dict(handle_rgb=(.92, .058, .018))), at=[.5761, .1299, .1307], quat=[-.0969, .8858, -.0050, .4537], **loose('metal', .050)),
        dict(name='mug', model=('mint_mug', dict(r=.049, height=.109)), at=[*MUG, TOP+.0002], yaw=125., **loose('metal', .30)),
        dict(name='crate', model='grey_crate', at=[.7402, -.1760, TOP+.0002], yaw=33.),
        dict(name='tray', model='pot_cutlery_tray', at=[*TRAY, UNDER], yaw=YAW),
        dict(name='pot', model='small_grey_pot', at=[.3720, .0125, TOP+.0002], yaw=-31., **loose('metal', .45)),
        dict(name='lid', model='pot_black_lid', at=[.3720, .0125, TOP+.0002+.0604+.0002], yaw=0., **loose('plastic', .16)),
        dict(name='marker', model='tape_expo_marker', at=[.6964, .1465, TOP+.0092], yaw=-65.),
        dict(name='basket', model='mesh_basket', at=[.3800, -.3300, TOP+.0002], yaw=25.),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('butter_knife_mug_to_tray'),
)


def success(r):
    p, tray, mug = r.points('knife'), r.frame('tray'), r.track('mug')
    q = (p-tray[1]) @ tray[0]                              # in the tray: x along it, z over its underside
    axis = r.frame('knife')[0][:, 0]
    hand = np.linalg.norm(p-r.frame('hand')[1], axis=1).min()
    return dict(put_down=r.falls('knife') < 1.3, in_tray=abs(q[:, 0]).max() < SIZE[0]/2-.008 and abs(q[:, 1]).max() < SIZE[1]/2-.008 and q[:, 2].max() < SIZE[2] and q[:, 2].min() > .004, lies=abs(axis[2]) < .17,
                mug_stays=np.linalg.norm((mug[-1]-mug[0])[:2]) < .06 and r.tilt('mug') < 30, still=r.speed('knife', last=.3) < .03, released=hand > .02,
                a_mm=1e3*(q[:, 0].mean()+SIZE[0]/2), b_mm=1e3*(SIZE[1]/2-q[:, 1].mean()), top_mm=1e3*q[:, 2].max(), low_mm=1e3*q[:, 2].min(), mug_mm=1e3*np.linalg.norm((mug[-1]-mug[0])[:2]), fall=r.falls('knife'), hand_mm=1e3*hand)
