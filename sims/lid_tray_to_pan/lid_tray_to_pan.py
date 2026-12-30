"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-14/Fri_Jul_14_17%3A13%3A33_2023/recordings/MP4/25455306.mp4 | 0–3.817 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take a smoky toy lid out of a black grill tray and lay it on a small blue pan. Recording: DROID PennPAL+acda9df3+2023-07-14-17h-13m-33s (a person teleoperates a Franka, CC-BY 4.0).

A white play table with a toy kitchen. The lid lies askew in the tray; the jaws take it across its strap (6.8 s, 17 mm), lift it, carry it 25 cm and let it down on the pan (13.6 s).
Measured: tray, lid, pan and the other things in both room cameras, the lid's tilt in the wrist camera. The table slopes by (.033, -.004); here it is level and the arm's stand is tilted a little instead.
The lid stands 3 mm further to the arm than clicked, within the error of measuring: there the fingertips take the strap without pressing on the lid. The pan stands 3 mm nearer to where the recorded hand lets go (29 of 37 places round it pass); in the video the lid drags it about 1 cm along at the end.
Guessed: weights (lid 45 g, pan 70 g, tray 110 g), friction.
The rule asks for the lid within 12 mm of the pan's middle, level, let go, the pan standing where it was.
The recorded hand holds the curved strap only just: steady 22 of 32. The Franka's path is ours, 32 of 32.
DOUBTFUL lid_tray_to_pan: start 21/32 with the tray + lid off by 5 mm and 4 deg."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0553                                              # white table
PAN = (.6105, -.1773)


scene = dict(
    title='Take the lid out of the black tray and put it on the blue pan', task='lid_tray_to_pan', exposure=.3, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.017, full=True, points=.005))),
    objects=[
        dict(name='table', model=('breakfast_table', dict(depth=1.02, y0=-.71, y1=.90)), at=[.304, -.107, TOP], yaw=-19.3),
        dict(name='pan', model=('toy_pan', dict(r=.0572)), at=[*PAN, TOP+.0003], yaw=-13.6, **loose('plastic', .07)),
        dict(name='pot', model='toy_pot', at=[.7256, .0007, TOP+.0003], yaw=154.9, **loose('plastic', .09)),
        dict(name='tray', model='grill_tray', at=[.4916, .0270, TOP+.0003], yaw=72.5, **loose('plastic', .11)),
        dict(name='lid', model='toy_lid', at=[.4972, -.0052, -.0328], quat=[-.0266, -.1684, -.1458, .9745], **loose('plastic', .045)),
        dict(name='bowl', model=('marker_cream_bowl', dict(r=.0395, height=.038)), at=[.9009, -.0974, TOP+.0003], **loose('plastic', .015)),
        dict(name='burger', model='toy_burger', at=[.430, -.325, TOP+.0043], **loose('plastic', .06)),
        dict(name='burger_plate', model=('play_bowl', dict(r=.052, foot=.044, height=.006, rgb=(.02, .34, .42), tag='teal')), at=[.430, -.325, TOP]),
        dict(name='red_bowl', model=('play_bowl', dict(rgb=(.86, .09, .03), tag='red')), at=[.8066, -.3769, TOP]),
        dict(name='kettle', model='play_teal_kettle', at=[1.11, .045, TOP], yaw=-60),
        dict(name='can', model='play_can', at=[.530, -.430, TOP]),
        dict(name='cup_green', model=('small_toy_cup', dict(rgb=(.06, .48, .18))), at=[.595, -.560, TOP]),
        dict(name='cup_blue', model=('small_toy_cup', dict(rgb=(.05, .06, .36))), at=[.595, -.560, TOP+.028]),
        dict(name='plate', model=('grey_plate', dict(r=.120)), at=[.760, -.690, TOP]),
        dict(name='oven', model=('breakfast_oven', dict(door_fixed=True)), at=[.8646, .2731, TOP], yaw=66.5),
        dict(name='basket', model='red_basket', at=[.5735, .3601, TOP], yaw=229),
        dict(name='stand', model='robot_stand', at=[0, 0, 0], quat=[0.002, 0.0165, -0.0, 0.9999]),
    ],
    views=views('lid_tray_to_pan'),
)


def success(r):
    lid, pan, tray = r.frame('lid')[1], r.frame('pan')[1], r.frame('tray')[1]
    return dict(on_pan=np.linalg.norm(lid[:2]-pan[:2]) < .012 and .015 < lid[2]-pan[2] < .030, flat=r.tilt('lid') < 6, put_down=r.falls('lid') < 1.,
                released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, still=max(r.speed(n) for n in ('lid', 'pan')) < .03,
                pan_stands=r.tilt('pan') < 30 and abs(r.frame('pan')[1][2]-r.frame('pan', 0)[1][2]) < .06, off_middle_mm=1e3*np.linalg.norm(lid[:2]-pan[:2]))
