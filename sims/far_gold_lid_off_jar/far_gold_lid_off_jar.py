"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-08-20/Sun_Aug_20_11%3A01%3A35_2023/recordings/MP4/23897859.mp4 | 0–3.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the gold lid off the glass jar and lay it on the table. Recording: DROID ILIAD+50aee79f+2023-08-20-11h-01m-35s (15.8 s; a person teleoperates a Franka, CC-BY 4.0), the recorded path unedited.

The recorded hand starts high above the table (above both room pictures), comes down over the jar, shuts its jaws across the lid (closed by 10.1 s, 65 mm), lifts it off and lays it on the bare table beside the jar (let go by 14.7 s). The lid only lies on the jar, it is not screwed.
The training start is 22 cm from the recorded one and lower (first place in `work`), because the recorded one is outside of both room pictures; there the wrist picture shows neither jar nor lid.

Measured with both room cameras: the table's height (.1045 under the arm's base), the jar (.1685 high, radius .042), the lid (66 mm wide, 10 mm high), spoon and whisk, the table's edges, the room fitted to both pictures.
Guessed: weights, the room behind the arm, which no camera shows. The whisk is fixed (its wires are thin). The jar is drawn pale and solid, not as clear glass: what is seen through the real jar is missing. The jaws grip the lid on 99 % of its way, and all the time it is in the air (`tools.grips`). Text actions succeed 7 of 10 times from the usual start: for RL only, not for demonstrations."""
from pathlib import Path

import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW, MIDDLE = -.1045, 56.2, [.785, .113]             # the table: height, the direction from its middle to the light wall, its middle
JAR, RIM = .1685, .0010                                    # the jar's height, the thickness of the lid's sheet (as in models/window_tray.py)
MOUTH = [.7505, -.0840]
RIDE = TOP+.0002+JAR-(.0100-.0006-RIM)+.0002               # the lid's lower rim: its plate lies on the jar's mouth

scene = dict(
    title='Take the gold lid off the glass jar and put it on the white table', task='far_gold_lid_off_jar', exposure=.1, start_over='path start',
    work=[[.42, .28, TOP+.18], *np.load(Path(__file__).with_name('far_gold_lid_off_jar.npz'))['work'].round(3).tolist()],         # the first: where the arm waits, so that the wrist picture does not show the thing
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.066, full=True, points=.005))),
    objects=[
        dict(name='lid', model='gold_jar_lid', at=[*MOUTH, RIDE], yaw=110, **loose('metal', .012)),
        dict(name='jar', model='clear_glass_jar', at=[*MOUTH, TOP+.0002], **loose('glass', .35)),
        dict(name='spoon', model=('serving_spoon', dict(length=.244)), at=[.7275, .0050, TOP+.0002], yaw=60.3, **loose('plastic', .055)),
        dict(name='whisk', model='whisk', at=[.6290, .3410, TOP+.0002], yaw=-23.),
        dict(name='den', model='small_den', at=[*MIDDLE, TOP], yaw=YAW),
        dict(name='stand', model=('robot_stand', dict(ground=round(TOP-.72, 4))), at=[0, 0, 0]),
    ],
    views=views('far_gold_lid_off_jar'),
)


def success(r):
    p, h, j = r.points('lid'), r.track('lid'), r.track('jar')
    return dict(on_table=-.003 < p[:, 2].min()-TOP < .004, flat=settled(r, 'lid'), was_on_jar=np.linalg.norm(h[0][:2]-j[0][:2]) < .01, beside_jar=np.linalg.norm(h[-1][:2]-j[-1][:2]) > .09, jar_stays=np.linalg.norm(j[-1]-j[0]) < .06 and r.tilt('jar') < 30,
                put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .03, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03)
