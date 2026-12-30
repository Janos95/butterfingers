"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/ILIAD/success/2023-06-04/Sun_Jun__4_19%3A33%3A17_2023/recordings/MP4/23897859.mp4 | 0–3.65 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Take the wine glass by its rim and stand it by the knobs of the toaster. Recording: DROID ILIAD+7ae1bcff+2023-06-04-19h-33m-17s (a person teleoperates a Franka, CC-BY 4.0).

The hand comes round the toaster, one jaw goes into the glass, the jaws close on its rim (8.7 s), lift it 20 cm, carry it over the toaster's corner, leaning by up to 25 degrees, stand it down 31 cm beside its first place, in front of the toaster's knobs (12.7 s), and let go.
Measured: glass, table and toaster together with the wrist camera from seven wrist pictures (all points within 5 mm); both room cameras agree. The glass is 21.0 cm high, 7.9 cm wide at the rim; the table 8.9 cm below the arm's foot.
The nuts in the glass are one piece with it. The glass's wall is 3 mm (the real one is about half of that), and it is drawn solid. Guesses: masses (glass with nuts 200 g, clear bowl 20 g), the room."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TABLE = -.0890
LENS = [.0331, -.07104, .13407, .01165, .98691, .1605, -.01112], 367.2, 0.         # IRIS's wrist camera, fitted to this recording
FROM, FRONT = np.array([.6753, .1487]), (.6465, -.1676)                            # the glass; the toaster under its right knob

scene = dict(
    title='Pick up the wine glass and stand it by the knobs of the toaster', task='wine_glass_round_toaster', exposure=0.,
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0030, full=True, points=.005))),
    objects=[
        dict(name='glass', model='marker_wine_glass', at=[*FROM, TABLE+.0003], **loose('glass', .20)),
        dict(name='bowl', model=('plain_cup', dict(r=.0470, height=.050, rgb=(.80, .78, .72), foot=.72)), at=[.4080, -.0660, TABLE+.0003], **loose('plastic', .020)),
        dict(name='toaster', model='cuisinart_toaster', at=[*FRONT, TABLE+.0002], yaw=21., joints={'knob': dict(joint='fixed')}),
        dict(name='power_box', model=('block', dict(size=(.182, .088, .050), r=.008, rgb=(.90, .90, .88), rough=.4)), at=[.4900, .1480, TABLE+.0002], yaw=12.2),
        dict(name='things', model='toaster_table', at=[0, 0, TABLE]),
        dict(name='room', model=('wooden_office', dict(table=(.255, 1.45, -.50, .0865), back=1.52, ground=-.74, wood='beech')), at=[0, 0, TABLE], yaw=12.2),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('wine_glass_round_toaster'),
)


def success(r):
    p, t = r.frame('glass')[1], r.track('glass')
    rot, at = r.frame('toaster')
    x, y = (rot.T @ (p-at))[:2]                                                    # as the toaster sees it: x < 0 lies before its knobs, y > .188 beside it
    low = r.points('glass')[:, 2].min()-TABLE
    return dict(lifted=t[:, 2].max()-t[0, 2] > .04, other_side=-.25 < x < -.045 and -.08 < y < .20, on_the_table=abs(low) < .003, upright=r.tilt('glass') < 5, put_down=r.falls('glass') < 1., still=r.speed('glass') < .03,
                bowl_stays=r.tilt('bowl') < 30, released=np.linalg.norm(r.points('glass')-r.frame('hand')[1], axis=1).min() > .02, x_mm=1e3*x, y_mm=1e3*y)
