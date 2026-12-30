"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-14/Fri_Jul_14_16%3A31%3A49_2023/recordings/MP4/23404442.mp4 | 0–2.83 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift a tall mug over an open laptop to its other side. Recording: DROID IRIS+938130c4+2023-07-14-16h-31m-49s (12.1 s; a person teleoperates a Franka, CC-BY 4.0; its text:
"Move the cup from the right to the left of laptop").

One finger goes into the mug, the other between its sleeve and the hand strap (6.5 s); the mug goes up 20 cm, over the screen's upper edge, and down behind the bottle (9.6 s), turned by 53 degrees.
The mug's first place comes from the hand (first the second room camera's picture: within 1 cm); size (178 mm high, radius 40 mm below, 48 mm above) from the first camera's picture at the end.
Laptop, bottle, plate, bowl and tub: fitted to both room pictures. In the recording the jaws stood 8 mm open on wall, foam sleeve and the strap's seam; the wall here is 5.5 mm of one hard piece.
Guesses: masses (mug .28 kg), friction of the sleeve (as rubber), the mug's bottom. Fork and wrapped cutlery are one body with the bowl. The jacket on the chair at the desk's edge is left out."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import loose
from engine.success import settled

TOP, YAW = -.003, 3.6

scene = dict(
    title='Move the black mug to the other side of the laptop', task='mug_over_laptop', exposure=.4, arm=dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0055, full=True, points=.005))),
    objects=[
        dict(name='room', model=('desk_study', dict(ground=-.838-TOP, cutlery=False)), at=[0, 0, TOP], yaw=YAW),
        dict(name='mug', model='flask_mug', at=[.8175, -.2342, TOP], yaw=232, **loose('rubber', .28)),
        dict(name='bottle', model='cream_bottle', at=[.5940, .2125, TOP], yaw=-78, **loose('metal', .60)),
        dict(name='plate', model='teal_plate', at=[.565, -.236, TOP+.0002], **loose('glaze', .55)),
        dict(name='bowl', model=('shallow_mosaic_bowl', dict(cutlery=True)), at=[.569, -.231, TOP+.0084], yaw=-125, **loose('glaze', .50)),
        dict(name='tub', model='blue_tub', at=[.468, .295, TOP], **loose('plastic', .20)),
        dict(name='stand', model='lab_stand', at=[0, 0, 0]),
    ],
    views=views('mug_over_laptop'),
)


def success(r):
    p, c = r.points('mug'), r.frame('mug')[1]
    return dict(on_desk=p[:, 2].min() < TOP+.003, rests=settled(r, 'mug'), on_the_left=c[1] > .20, put_down=r.falls('mug') < 1., still=r.speed('mug', last=.5) < .02, released=np.linalg.norm(p-r.frame('hand')[1], axis=1).min() > .03,
                others_there=all(np.linalg.norm(r.frame(n)[1]-r.frame(n, 0)[1]) < .06 and r.tilt(n) < 30 for n in ('bottle', 'plate', 'bowl', 'tub')))
