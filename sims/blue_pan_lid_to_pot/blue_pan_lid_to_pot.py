"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-14/Fri_Jul_14_17%3A07%3A42_2023/recordings/MP4/25455306.mp4 | 0–4.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the smoky lid off the teal play pan and put it on the black play pot. Recording: DROID PennPAL+acda9df3+2023-07-14-17h-07m-42s (18.6 s, a person teleoperates a Franka, CC-BY 4.0).

12.1 s: the jaws close on the grey strap over the lid (14 mm), which lies 1 cm off the middle of the pan, over its rim; it is lifted 11 cm, carried over and let go on the pot at 14.9 s; 16 s: up and away.
Measured in both room cameras (the first was called DOUBTFUL by `droid fix`; its outline lies on the arm in three frames): rims of pan and pot and the lid's edge as circles (0.5 to 3 px), radii 57, 57 and 56 mm as in the
sims of the same toys from another day; table from a battery and the strips of tape, tray, basket, oven, kettle, bowls by single points on the table (1 to 3 cm).
The Franka's path is ours, not the recorded one: along that its blunt finger ends stood on the lid beside the strap. It takes the same strap from above at the highest place of the bow,
its finger tips a few mm over the lid, goes straight up, across and down, and lets go 1 cm above the pot.
Guesses: weights, friction by material. The smoky lid is drawn solid and dark (no glass here). In the video it leans by some degrees on the pan, here it lies flat. The table's far things (bottle, screwdriver) are left out."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0885                                              # white table
PAN, POT = (.6743, -.1722), (.7358, -.0376)


scene = dict(
    title='Take the lid off the blue pan and put it on the black pot', task='blue_pan_lid_to_pot', exposure=.3, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.014, full=True, points=.005))),
    objects=[
        dict(name='table', model=('breakfast_table', dict(depth=1.02, y0=-.71, y1=.90)), at=[.304, -.107, TOP], yaw=-19.3),
        dict(name='pan', model=('toy_pan', dict(r=.0572)), at=[*PAN, TOP+.0003], yaw=-70, **loose('plastic', .07)),
        dict(name='pot', model='toy_pot', at=[*POT, TOP+.0003], yaw=176, **loose('plastic', .09)),
        dict(name='lid', model='toy_lid', at=[.6660, -.1780, TOP+.0214], yaw=-50, **loose('plastic', .045)),
        dict(name='tray', model='breakfast_black_tray', at=[.463, -.006, TOP+.0003], yaw=67, **loose('plastic', .11)),
        dict(name='burger', model='toy_burger', at=[.456, -.397, TOP+.0043], **loose('plastic', .06)),
        dict(name='bowl', model='play_bowl', at=[.838, -.135, TOP+.0003], **loose('plastic', .015)),
        dict(name='burger_plate', model=('play_bowl', dict(r=.052, foot=.044, height=.006, rgb=(.02, .34, .42), tag='teal')), at=[.456, -.397, TOP]),
        dict(name='red_bowl', model=('play_bowl', dict(rgb=(.86, .09, .03), tag='red')), at=[.835, -.434, TOP]),
        dict(name='kettle', model='play_teal_kettle', at=[1.055, 0, TOP], yaw=-60),
        dict(name='can', model='play_can', at=[.535, -.432, TOP]),
        dict(name='cup_green', model=('small_toy_cup', dict(rgb=(.06, .48, .18))), at=[.609, -.575, TOP]),
        dict(name='cup_blue', model=('small_toy_cup', dict(rgb=(.05, .06, .36))), at=[.609, -.575, TOP+.028]),
        dict(name='plate', model=('grey_plate', dict(r=.120)), at=[.783, -.778, TOP]),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.865, .262, TOP], yaw=69),
        dict(name='basket', model='red_basket', at=[.575, .360, TOP], yaw=229),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    real={'lid': .112}, back=.005,                           # the strap is only 3 mm thick and 10 mm above the lid; the Franka's blunt tips would press on the lid
    views=views('blue_pan_lid_to_pot'),
)


def success(r):
    lid, pot, pan = r.frame('lid')[1], r.frame('pot')[1], r.frame('pan')[1]
    return dict(
        on_pot=np.linalg.norm(lid[:2]-pot[:2]) < .030 and .055 < lid[2]-pot[2] < .080, flat=r.tilt('lid') < 12, off_pan=np.linalg.norm(lid[:2]-pan[:2]) > .10,
        was_on_pan=np.linalg.norm((r.track('lid')[0]-r.track('pan')[0])[:2]) < .030, put_down=r.falls('lid') < 1., released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03,
        still=max(r.speed(n) for n in ('lid', 'pot', 'pan')) < .03, pot_and_pan_stand=all(r.tilt(n) < 30 and abs(r.frame(n)[1][2]-r.frame(n, 0)[1][2]) < .06 for n in ('pot', 'pan')), off_middle_mm=1e3*np.linalg.norm(lid[:2]-pot[:2]))
