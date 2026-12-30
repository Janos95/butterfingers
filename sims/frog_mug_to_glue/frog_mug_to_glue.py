"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-05-09/Tue_May__9_01%3A19%3A51_2023/recordings/MP4/20103212.mp4 | 0–3.3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the green mug beside the green glue stick, on the side the mug starts on. Recording: DROID CLVR+236539bc+2023-05-09-01h-19m-51s (13.9 s, CC-BY 4.0).

The hand comes 58 cm, 10.2 s the jaws pinch the wall of the mug (9 mm), it is carried 36 cm and let go upright at 13.1 s, 16 cm beside the glue stick.
Table and room: edges, legs, posts and carton of the lab in both room cameras. Mug: rim, foot and handle in both, 2 to 3 mm; it stands 3 mm nearer to the arm than clicked, so that the finger inside does not cut the wall.
The replay ends 157 mm beside the glue stick, the real mug 163 mm.
Guesses: the mug weighs 300 g and its wall is 4.6 mm; the glue stick weighs 38 g; the office behind the glass is only roughly there.
The rule: the mug stands less than 20 cm from the glue stick, on the side facing the starting mug (+Y, within 60 degrees), and the glue stick was not pushed. The mug starts about 50 cm from the glue stick.
A mug that is dragged there at one finger, or lands there upright from a few mm, is accepted: it stands where the text wants it."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, MUG, GLUE = -.0625, (.6540, .1862), (.6173, -.3183)
scene = dict(
    title='Stand the green mug beside the green glue stick, between the stick and the spot where the mug started.', task='frog_mug_to_glue', exposure=.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0065, full=True, points=.005))),
    objects=[
        dict(name='table', model='frog_white_table', at=[0, 0, TOP]),
        dict(name='mug', model='frog_mug', at=[*MUG, TOP+.0002], yaw=-140, **loose('glaze', .30)),
        dict(name='glue', model='green_glue_stick', at=[*GLUE, TOP+.0002], yaw=20, **loose('plastic', .038)),
        dict(name='stand', model='frog_black_stand', at=[0, 0, 0]),
        dict(name='room', model='glass_office', at=[0, 0, 0]),
    ],
    views=views('frog_mug_to_glue'),
)


def success(r):
    m, g = r.frame('mug')[1], r.frame('glue')[1]
    d = (m-g)[:2]
    way = np.linalg.norm(d)
    hand = np.linalg.norm(r.points('mug')-r.frame('hand')[1], axis=1).min()
    return dict(beside=.055 < way < .20, on_its_side=d[1] > .5*way, rests=settled(r, 'mug') and abs(r.points('mug')[:, 2].min()-TOP) < .004,
                glue_stands=r.tilt('glue') < 30 and np.linalg.norm(r.track('glue')[-1, :2]-r.track('glue')[0, :2]) < .06,
                put_down=r.falls('mug') < 1.3, still=max(r.speed(n) for n in ('mug', 'glue')) < .03, hand_clear=hand > .02,
                way_mm=1e3*way, side=d[1]/way, fall=r.falls('mug'), hand_mm=1e3*hand)
