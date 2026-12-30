"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-26/Thu_Oct_26_15%3A28%3A04_2023/recordings/MP4/20252535.mp4 | 0–5.667 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the little drawer of the roll-top desk shut and hang the roll of tape on its knob. Recording: DROID TRI+52ca9b6a+2023-10-26-15h-28m-04s.

The open jaws push the upper right drawer shut (8.9 to 13.4 s, 11 cm), the hand takes the roll of wide orange tape from the desk, one jaw in its hole (16.1 s, measured 26 mm), turns
its axis level, holds it before the drawer and lets it down on the brass knob (22.8 s); there it hangs, its back against the drawer.

Measured in both room cameras (1 to 3 px): desk top, front edge and its direction (8.5 degrees), cubbies, cheeks, drawer open and shut, knob, book, remote, sheet; the roll's rims in both
cameras at the start and at the end (117 and 79 mm across, 48 mm wide). At the start the roll leans on the bowl of a spoon. Guesses: weights, depth of the drawer, the side of the desk's
back, everything on its roof and below it. Left out: the lamp's cable, the cords on the desk; the drawer runs 1 cm askew, as it stood when open.
ready --physics: DOUBTFUL. Start 21/32 with the hand off by 5 mm: the hole's upper edge meets a knob of 18 mm. Width: jaws 21.9 mm apart, recorded 25.9; the roll's wall is 19 mm by its rims
in the pictures. The drawer runs 113 mm, 109 in the video.
The desk stands 2 mm lower than clicked, within the error of the clicks: at the clicked height the roll went up to 1.3 mm into the pads as it meets the drawer (22.2 s), here .5 to .7,
also 1 and 2 mm further in or out.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose, slide

TOP, YAW = -.017, 8.5                                    # writing surface, direction of the desk
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))


def on(x, y, z=.0004):
    """A place given in the desk's frame."""
    return [round(float(v), 4) for v in (x*C-y*S, x*S+y*C, TOP+z)]


def leaning(tilt, towards):
    """Quaternion of a thing whose upper end leans `tilt` degrees to `towards` (degrees in the desk's frame)."""
    a, b = np.radians(tilt)/2, np.radians(towards+YAW)
    return [float(-np.sin(a)*np.sin(b)), float(np.sin(a)*np.cos(b)), 0., float(np.cos(a))]


scene = dict(
    title='Push the open little drawer shut and hang the roll of tape on its knob', task='tape_on_drawer_knob', exposure=.4, real={'desk/drawer': .109}, then=dict(seconds=1., move=(0, 0, 0)),
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.026, full=True, points=.005))),
    objects=[
        dict(name='desk', model='roll_desk', at=[0, 0, TOP], yaw=YAW, joints={'drawer': slide(.35, 'wood')}),
        dict(name='tape', model='wide_tape', at=on(.690, -.4745, .0083), quat=leaning(7.6, 196), **loose('paper', .25)),
        dict(name='spoon', model=('steel_spoon', dict(L=.220, a=.034, b=.0215)), at=on(.737, -.262), yaw=-94.5+YAW, **loose('metal', .045)),
        dict(name='band', model='red_band', at=on(.688, -.474), yaw=-35+YAW, **loose('plastic', .012)),
        dict(name='car', model='orange_toy_car', at=on(.552, -.512), yaw=180+18+YAW, **loose('plastic', .09)),
        dict(name='things', model='rolltop_desk_things', at=[0, 0, TOP], yaw=YAW),
        dict(name='room', model='white_study', at=[0, 0, TOP]),
        dict(name='stand', model=('robot_stand', dict(ground=-.762)), at=[0, 0, 0]),
    ],
    views=views('tape_on_drawer_knob'),
)


def success(r):
    d = r.points('desk/drawer', 'desk')                  # its knob stands out furthest to the front
    knob = r.points('desk/drawer')[d[:, 0] < d[:, 0].min()+.010].mean(0)
    x, y, along = r.local(knob, 'tape')
    hand = np.linalg.norm(r.points('tape')-r.frame('hand')[1], axis=1).min()
    return dict(drawer_shut=1e3*r.angle('desk/drawer') < 8, knob_in_the_roll=bool(np.hypot(x, y) < .0395 and abs(along) < .024), hangs_free=r.points('tape')[:, 2].min() > TOP+.05,
                swings_gently=r.speed('tape') < .35, let_go=hand > .05,
                drawer_mm=1e3*r.angle('desk/drawer'), knob_off_mm=1e3*np.hypot(x, y), knob_deep_mm=1e3*(along+.024), lowest_mm=1e3*(r.points('tape')[:, 2].min()-TOP), speed=r.speed('tape'), hand_mm=1e3*hand)
