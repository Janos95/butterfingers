"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-12-12/Tue_Dec_12_15%3A48%3A42_2023/recordings/MP4/20252535.mp4 | 0–3.33 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the top left wire tray out of the wardrobe. Recording: DROID TRI+52ca9b6a+2023-12-12-15h-48m-42s (14.1 s, a person teleoperates a Franka, CC-BY 4.0).

The hand comes down over the shut tray with its jaws open, reaches behind the tray's wooden front bar (10.5 s), and draws it out by about 27 cm (to 12 s) without ever closing: a hooked
finger, not a grip. Then it rises and looks into the tray, where a crumpled grey shirt lies. It is the same wardrobe at the same place as in wardrobe_tray_in, filmed 20 minutes earlier.
Measured: the wardrobe is taken over from that sim and fits the new pictures; the tray's way from the hand's; the shirt's place and size from the wrist picture at the end.
In the sim the recorded hand pulls the tray 29 cm, the Franka 27 cm. The recorded arm turns joint 6 to 4.15 rad, more than ours may (3.75), so ours pulls in another posture (96 % on the path).
Guesses: the shirt is one stiff heap of .2 kg (real cloth sags and spreads wider), the runner's friction, all of the wardrobe that no camera shows. The real room is yellower and darker.
The tray comes out 32.9 cm, then the arm's stand is in its way.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

WARDROBE_AT = [.450, .055, .034]                         # the middle of the shut tray's front, at its top
YAW = -3.8

scene = dict(
    title='Pull the top wardrobe tray out, at least 18 cm', task='wardrobe_tray_out', exposure=-1.2,
    arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))),
    objects=[
        dict(name='wardrobe', model=('wardrobe', dict(tray_q0=0.)), at=WARDROBE_AT, yaw=YAW, joints={'tray': dict(slide(.9, 'runner'), q0=0., limits=[0., .329])}),
        dict(name='shirt', model='shirt_heap', at=[*(WARDROBE_AT[:2]+np.array([.225, -.030])).tolist(), WARDROBE_AT[2]-.095+.0092], yaw=20., **loose('cloth', .20)),
        dict(name='stand', model=('robot_stand', dict(ground=-.86)), at=[0, 0, 0]),
    ],
    views=views('wardrobe_tray_out'),
    real={'wardrobe/tray': .27},
)


def success(r):
    q = r.angle('wardrobe/tray')
    return dict(open=q > .18, still=r.speed('wardrobe/tray', last=.5) < .03, hand_clear=np.linalg.norm(r.points('wardrobe/tray')-r.frame('hand')[1], axis=1).min() > .03, pulled_mm=1e3*q)
