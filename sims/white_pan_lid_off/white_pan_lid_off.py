"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-04/Sun_Jun__4_21%3A18%3A35_2023/recordings/MP4/23897859.mp4 | 0–2.95 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

The glass lid is taken off a white saucepan by its wooden knob and laid on the table. DROID ILIAD+7ae1bcff+2023-06-04-21h-18m-35s, 13 s, the recorded path unedited.

The jaws close on the knob (36 mm) at 7.8 s (frame 110), lift the lid 11 cm, carry it 25 cm and let go at 11.8 s with the lid on the table.
Measured with both room cameras: rim of the lid and foot of the pan as circles (lid radius 87.5 mm, pan 84 mm), the knob's top and bottom on the pan and on the table. The knob is 71 mm lower in the end, the rim 83 mm
above the table at the start: so a skirt of 10 to 12 mm under the rim, which nobody sees, stands in the pan at first and on the table in the end. Table z -.038.
Pan and lid stand 6 mm nearer to the arm's right than the clicks say: by that much the second camera draws the recorded hand beside the real one at the grip.
There is no glass: the lid is drawn as solid grey. The pan's content (a marshmallow, a red thing) is left out. Guesses: weights, the skirt's thickness and its 1 to 2 mm of play in the pan, the room.
"""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose

TOP = -.038
scene = dict(
    title='Take the lid off the white pan and lay it on the table', task='white_pan_lid_off', exposure=-.2, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.036, full=True))),
    objects=[
        dict(name='room', model=('wooden_office', dict(table=(.186, 1.25, -.720, .020), wood='beech', back=2.7, left=2.2, right=-2.6, ground=-.72, board=False, wall_rgb=(.50, .51, .53), panel=(1.36, 1.40, -.45, 1.1, .62))), at=[0, 0, TOP], yaw=33.),
        dict(name='pan', model='office_white_pan', at=[.693, -.097, TOP+.0003], yaw=195.7, **loose('metal', .75)),
        dict(name='lid', model='office_glass_lid', at=[.690, -.098, TOP+.0003+.0830-.0096+.0003], yaw=0., **loose('wood', .33)),
        dict(name='bottle', model=('water_bottle', dict(r=.033, height=.205, rgb=(.10, .60, .14), label=(.82, .84, .84))), at=[.630, .246, TOP+.0002]),
        dict(name='cup', model=('low_cup', dict(r=.0410, foot=.0385, height=.090, rgb=(.075, .075, .080))), at=[.768, .088, TOP+.0003], **loose('glaze', .28)),
        dict(name='bin', model=('flip_bin', dict(size=(.15, .195, .290), rgb=(.035, .035, .038))), at=[.905, -.018, TOP+.0002], yaw=33.),
        dict(name='blue_bin', model=('flip_bin', dict(size=(.24, .30, .420), rgb=(.045, .045, .42))), at=[.890, .285, TOP+.0002], yaw=33.),
        dict(name='tin', model='meat_tin', at=[.566, -.300, TOP+.0002], yaw=125.),
        dict(name='box', model=('block', dict(size=(.185, .130, .028), r=.005, rgb=(.88, .88, .88), rough=.35)), at=[.432, .232, TOP+.0002], yaw=31.),
        dict(name='white_cup', model=('low_cup', dict(r=.042, foot=.030, height=.085, rgb=(.88, .88, .88))), at=[.375, -.055, TOP+.0422], quat=[0., .7071, 0., .7071]),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('white_pan_lid_off'),
)


def success(r):
    p, q = r.frame('lid')[1], r.frame('pan')[1]
    low = r.points('lid')[:, 2].min()-TOP
    return dict(put_down=r.falls('lid') < 1., off=np.linalg.norm((p-q)[:2]) > .15, on_table=-.004 < low < .004, flat=not 5 <= r.tilt('lid') <= 135, still=r.speed('lid', last=.3) < .03, let_go=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .02,
                pan_stays=np.linalg.norm((r.track('pan')[-1]-r.track('pan')[0])[:2]) < .06)
