"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/RAIL/success/2023-10-09/Mon_Oct__9_09%3A49%3A24_2023/recordings/MP4/20521388.mp4 | 0–2.4 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the red toy tomato out of the small steel pan and put it on the desk. Recording: DROID RAIL+d027f2ae+2023-10-09-09h-49m-24s (10 s; a person teleoperates a Franka, CC-BY 4.0), the recorded path unedited.

The hand starts over the arm's own table with the desk outside of its first wrist picture (the tomato 41 degrees from its middle), goes to the pan (to 5 s), shuts its jaws on the tomato (6.1 s, 41 mm), lifts it 13 cm, carries it 16 cm to the
left as the arm sees it, sets it on the bare desk between cloth, green block and pan and lets go (9.2 s). The training start stands off to the side (first place in `work`: where the recorded hand starts), so the wrist picture does not show the thing.

Measured with both room cameras: the pan's rim as a circle (1 px; 136 mm wide), tomato, sauce bottle, green and yellow block, cloth, toy doughnut (rays pass within 1 to 5 mm), the desk's corners and height (.0545 under the arm's base, taken as level);
desk, stand and room are those of green_corn_in_red_bowl, recorded 49 minutes later.
Guessed: weights, the pan's floor (92 mm, from the wrist picture), the cloth's back. The cloth is fixed. Not there: bits of green tape on the desk.
Added: one second of rest after the recording, in which the tomato stops rocking."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

Z = -.0545                                                 # the desk's top
PAN = [.5882, -.1677]

scene = dict(
    title='Take the red tomato out of the steel pan and put it on the brown desk', task='far_tomato_out_of_pan', exposure=.4, start_over='path start',
    work=[[.26, .09, Z+.11], *np.load(Path(__file__).with_name('far_tomato_out_of_pan.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.041, full=True, points=.005))),
    objects=[
        dict(name='tomato', model='red_tomato', at=[.5970, -.1680, Z+.0002+.0012+.0003], **loose('plastic', .030)),
        dict(name='pan', model='small_steel_pan', at=[*PAN, Z+.0002], yaw=-42.5, **loose('metal', .16)),
        dict(name='bottle', model=('sauce', dict(r=.0172, shoulder=.0830, height=.1130)), at=[.7050, -.1195, Z+.0002], **loose('plastic', .04)),
        dict(name='green_block', model=('octagon', dict(r=.0215, height=.0410, rgb=(.015, .30, .24))), at=[.7255, .0370, Z+.0002], yaw=5, **loose('wood', .030)),
        dict(name='yellow_block', model=('stacking_block', dict(size=(.0280, .0400, .0490), rgb=(.88, .78, .02))), at=[.6975, .1790, Z+.0002], yaw=-6.5, **loose('wood', .035)),
        dict(name='donut', model='toy_donut', at=[.4660, -.2530, Z+.0002], yaw=20, **loose('plastic', .03)),
        dict(name='cloth', model='window_orange_cloth', at=[.4375, -.0240, Z+.0002]),
        dict(name='desk', model=('walnut_desk', dict(size=(.450, .627), shelf=(.445, .640, .1400))), at=[.4386, -.3123, Z], yaw=4.2),
        dict(name='stand', model=('rail_stand', dict(clamps=(-.120, .240))), at=[0, 0, 0]),
        dict(name='room', model='rail_lab', at=[0, 0, 0]),
    ],
    views=views('far_tomato_out_of_pan'), then=dict(seconds=1., move=(0, 0, 0)),                     # it still rocks as the recording ends
)


def success(r):
    p, q = r.points('tomato'), r.points('tomato', 'pan')
    was = r.points('tomato', 'pan', i=0)
    return dict(on_desk=-.003 < p[:, 2].min()-Z < .004, out_of_pan=np.hypot(q[:, 0], q[:, 1]).min() > .072, was_in_pan=np.hypot(was[:, 0], was[:, 1]).max() < .068,
                pan_stands=r.tilt('pan') < 30 and np.linalg.norm(r.frame('pan')[1]-r.frame('pan', 0)[1]) < .06, put_down=r.falls('tomato') < 1.3, still=r.speed('tomato') < .04,
                released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03)
