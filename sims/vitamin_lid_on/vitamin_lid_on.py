"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-20/Mon_Nov_20_21%3A26%3A04_2023/recordings/MP4/23804457.mp4 | 0–5.28 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Put the white lid, which lies on the counter, on the open vitamin bottle. Recording: DROID WEIRD+5a211037+2023-11-20-21h-26m-04s (22.3 s; a person teleoperates a Franka, CC-BY 4.0), one minute after
vitamin_lid_off, the arm on another place.

8.0 the jaws close on the lying lid (51 mm; one finger comes first and draws it 1 cm), 8.8 lift it, hold it over the bottle from 12 s on, let it go at 18.9, go up. Nobody turns it.
Measured and guessed as in vitamin_lid_off; the lid's end is its circle in both cameras after the hand has gone (1 px), the bottle stands under it.
The Franka's path is ours, not the recording's (the hand path: the same lid from the same place onto the same bottle, gripped 5 degrees tilted, let go 12 mm above the neck): its wider
hand passed only 1 of 32 along the recorded path. Do not run tools.retarget on it.
The counter lies 3 mm higher than in vitamin_lid_off, within what the cameras tell: at -.009 the hand let the lid go 8 mm above its place, and with .7 of the friction only 14 of 32
lids came to lie on the neck; at -.006 it is 6 mm and 25 of 32 (31 of 32 with the usual friction)."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import loose

TOP, YAW, O = -.006, -64., (.0385, 1.0467)               # counter; the kitchen's direction and origin
c, s = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
NECK = .0940                                             # height of the lid's edge above the bottle's foot when it lies on the neck


def at(x, y, z=0.):
    """x to the right along the kitchen's front, y to the wall, z above the counter."""
    return [O[0]+c*x-s*y, O[1]+s*x+c*y, TOP+z]


scene = dict(
    title='Put the white lid on the open vitamin bottle', task='vitamin_lid_on', exposure=.9,
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.0515, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='vitamins_stove_kitchen', at=at(0, 0), yaw=YAW),
        dict(name='bottle', model='vitamin_bottle', at=[.5366, .3970, TOP+.0002], yaw=-40, **loose('plastic', .13)),
        dict(name='lid', model='vitamin_lid', at=[.5762, .2960, TOP+.0002], **loose('plastic', .009)),
        dict(name='spray', model='white_spray', at=at(.812, .297, .0002), yaw=YAW-90, **loose('plastic', .55)),
        dict(name='stand', model=('robot_stand', dict(ground=-.923)), at=[0, 0, 0]),
    ],
    views=views('vitamin_lid_on'), clearance=2.8,
)


def success(r):
    lid, bottle, was = r.frame('lid')[1], r.frame('bottle')[1], r.track('bottle')
    return dict(lid_on_bottle=np.linalg.norm((lid-bottle)[:2]) < .005 and abs(lid[2]-bottle[2]-NECK) < .0025 and r.tilt('lid') < 4,
                bottle_stands=r.tilt('bottle') < 30 and np.linalg.norm(was[-1]-was[0]) < .06, put_down=r.falls('lid') < 1.3, still=r.speed('lid') < .02,
                released=np.linalg.norm(r.points('lid')-r.frame('hand')[1], axis=1).min() > .03, off_mm=1e3*np.linalg.norm((lid-bottle)[:2]), bottle_moved_mm=1e3*np.linalg.norm(was[-1]-was[0]))
