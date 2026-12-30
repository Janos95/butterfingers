"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-11-02/Thu_Nov__2_12%3A04%3A05_2023/recordings/MP4/29431508.mp4 | 5.6–7.33 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Lift two grey bowls that stand in each other together and put them into the light bowl. Recording: DROID TRI+52ca9b6a+2023-11-02-12h-04m-05s from 22.4 s to its end at 31 s (a person teleoperates a Franka, CC-BY 4.0).

One finger goes into the upper bowl, the other stays outside the lower one; the jaws take both rims at once (24.7 s, 15 mm), lift the pair, carry it over the light bowl and let go (29 s).
Rims measured by circles in both room cameras: grey bowls 169 mm wide and 72 mm high, the upper one 19 mm higher; the light bowl (two in each other, one thing here) 222 mm wide, 70 mm high. The table by the lower bowl's rim.
The office was measured in recordings of the day before (bowl_off_stack); the arm stood elsewhere then, so table, board and basket are shifted, 2 to 5 cm off, the pine cupboard fitted by its own corners.
Guessed: weights from the volume (140 g a grey bowl, 400 g for the light ones), the thickness of the walls. The two grey bowls are one body here. As two bodies the replay passes as well (32 of 32 with both hands, Franka overlap .41 mm: the jaws do hold both rims),
but `ready` wants 30 % of each in sight, and of the lower one 28 % is. So a grip on the upper rim alone lifts both, as with walls that wedge. Left out: a glass, a cable, a mug.
DOUBTFUL (ready --physics): width 2.4-6.7 s: jaws 9.2 mm apart, recorded 14.6, touched -18 mm behind the pads. The two real rims together are thicker than the two here; how thick each is, the videos do not show.
The first part of the recording (two misses, then the upper bowl taken out of the light one and put into the other) was tried twice: here the bowl slips a little in the jaws and lands 2 cm beside its place."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP = -.0782                                             # the table
SHIFT = [-.075, -.164, TOP+.0216]
X, Y = .5539, .2708

scene = dict(
    title='Pick up both grey bowls together and put them into the wide light bowl', task='bowl_pair_in_light', exposure=.50,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.010, full=True, points=.005))),
    objects=[
        dict(name='pair', model='grey_pair', at=[X, Y, TOP], **loose('plastic', .28)),
        dict(name='light', model='two_light_bowls', at=[.6347, .0181, TOP], **loose('plastic', .40)),
        dict(name='table', model=('white_office_table', dict(bean=False)), at=SHIFT),
        dict(name='room', model=('board_office', dict(cams=False)), at=SHIFT),
        dict(name='basket', model='hip_basket', at=SHIFT),
        dict(name='cupboard', model='pine_cupboard', at=[-.0754, -.2267, SHIFT[2]], yaw=3.9),
        dict(name='stand', model=('robot_stand', dict(ground=round(-.760+SHIFT[2], 4))), at=[0, 0, 0]),
    ],
    views=views('bowl_pair_in_light'),
)


def success(r):
    c, hand = ('pair', 'light'), r.frame('hand')[1]
    b, l = (r.frame(n)[1] for n in c)
    return dict(pair_in_light=bool(np.linalg.norm((b-l)[:2]) < .045 and .015 < b[2]-TOP < .045), upright=max(map(r.tilt, c)) < 12,
                light_stands=abs(l[2]-TOP) < .003 and r.tilt('light') < 4, light_stays=np.linalg.norm(r.track('light')[-1]-r.track('light')[0]) < .06,
                released=min(np.linalg.norm(r.points(n)-hand, axis=1).min() for n in c) > .03, put_down=max(map(r.falls, c)) < 1.3, still=max(map(r.speed, c)) < .03, tilt=max(map(r.tilt, c)), off_mm=1e3*np.linalg.norm((b-l)[:2]))
