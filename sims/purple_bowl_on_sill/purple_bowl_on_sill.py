"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-07/Tue_Nov__7_14%3A46%3A16_2023/recordings/MP4/20252535.mp4 | 0–2.92 s (59 fps video, 3.9× the robot’s speed) | Licence: CC BY 4.0

Put the purple plastic bowl on the yellow dish, both on a kitchen's window sill. Recording: DROID TRI+52ca9b6a+2023-11-07-14h-46m-16s (11.9 s; a person teleoperates a Franka, CC-BY 4.0).

The jaws take the bowl by its rim from above and in front (5.9 s, 3 mm), lift it 5 cm, carry it 17 cm to the right over the dish's rim, 1 to 2 cm above it, and let go with it on the dish (9.3 s).
Measured in both room cameras (FINE, 0.7 px): the bowl standing, in the air and at the end by its outline (circles fitted to rim and foot, 0 to 2 px): 115 mm wide, 44 high, its side only 15 degrees from upright; the dish 188 mm wide; the two flanges
of the tap give the wall. The bowl's height comes from the frames in which it hangs free: on the sill its pink reflection looks like a part of it. The hand's own place at the grip and at the end agrees with these to 3 mm.
The dish is wider than the sill and leans 7 degrees over its edge, in the video too (6 to 8, by the bowl on it at the end); it stands so by itself, nothing holds it.
The sink is the one of wall_tap_open; there the sill stands 2 cm higher, which was never measured, here it is.
Guesses: the weights (bowl 60 g, dish 90 g), what lies in and around the sink (one click each), the garden behind the window. The low sun of the video is not there. The hand is half hidden by the arm in the outside picture (0.55 of it seen at the start)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

ROOM = [.785, 0., -.0890]
SILL = ROOM[2]+.3370+.0012

scene = dict(
    title='Put the purple bowl on the yellow plate on the window sill', task='purple_bowl_on_sill', exposure=.4, arm=dict(arm(), hand=('robotiq_hand', dict(grip=.003, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model=('wall_tap_sink', dict(ground=-.72-ROOM[2], sill=.3370, lip=-.020, blind=False)), at=ROOM, yaw=2.5),
        dict(name='things', model='play_sink_things', at=ROOM, yaw=2.5),
        dict(name='bowl', model='purple_bowl', at=[.7961, -.1904, SILL+.0002], **loose('plastic', .060)),
        dict(name='plate', model='yellow_dish', at=[.7920, -.3695, SILL+.0002], **loose('plastic', .090)),
        dict(name='stand', model=('robot_stand', dict(ground=-.72, x1=.18)), at=[0, 0, 0]),
    ],
    views=views('purple_bowl_on_sill'),
)


def success(r):
    b, p = r.points('bowl'), r.points('plate')
    c, d = b.mean(0), p.mean(0)
    hand = np.linalg.norm(b-r.frame('hand')[1], axis=1).min()
    return dict(on_plate=np.hypot(*(c-d)[:2]) < .045 and .003 < b[:, 2].min()-p[:, 2].min() < .016, upright=r.tilt('bowl') < 30, plate_stays=np.linalg.norm(r.track('plate')[-1]-r.track('plate')[0]) < .06 and r.tilt('plate') < 30,
                put_down=r.falls('bowl') < 1., released=hand > .03, still=max(r.speed('bowl'), r.speed('plate')) < .03)
