"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-07-05/Wed_Jul__5_15%3A53%3A34_2023/recordings/MP4/23404442.mp4 | 0–5.1 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull a wide kitchen drawer open by its bar handle.
Recording: DROID IRIS+85a5958f+2023-07-05-15h-53m-34s (21.7 s; a person teleoperates a Franka, CC-BY 4.0).
The hand starts high beside the unit, turned by 50 degrees, goes down in front of the bar (6 s), shuts its jaws on it (8.1 s, gap 13 mm), pulls the drawer 32 cm out (9 to 14 s), lets go and rises.
Measured in a recording 22 seconds before, without the arm's table being moved: the front's corners, the bar's ends, the counter's edges and the gap of the doors were clicked in both room cameras, there and in the
recording 15h-44m-47s of the same hour (2 to 7 mm apart).
Guesses: the drawer's weight (6 kg with what is in it) and its runners (ball bearings).
What lies in the drawer is part of it; the back of the niche, the
fridge's far side and the room behind the robot are drawn from little.
The Franka's path is ours, not the recorded one: it shuts its jaws around the same bar and pulls as far.
Do not run tools.retarget on it."""
import numpy as np

from models.scenes.robot_views import IRIS, arm, views
from engine.materials import slide

YAW, X, Y, TOP = -20.3, .7543, .0328, .1425              # direction from the drawer's front to the wall, its middle; the counter's height
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=.0120, full=True, points=.005)))
scene = dict(
    title='Pull the wide drawer under the white counter open by its handle, at least 22 cm', task='nook_drawer_open', exposure=0., arm=HAND, real={'nook/drawer': .32}, back=.012,
    objects=[
        dict(name='nook', model='drawer_nook', at=[X, Y, 0], yaw=YAW, joints={'drawer': dict(slide(6., 'bearing'), q0=0.)}),
        dict(name='things', model='nook_things', at=[X, Y, TOP], yaw=YAW),
        dict(name='stand', model=('casserole_stand', dict(ground=-.7725)), at=[0, 0, 0]),
    ],
    views=views('nook_drawer_open'),
)


def success(r):
    q = r.angle('nook/drawer')
    return dict(open=q > .22, still=abs(q-r.angle('nook/drawer', -min(30, len(r.states)))) < .004,
                let_go=np.linalg.norm(r.points('nook/drawer')-r.frame('hand')[1], axis=1).min() > .03, opened_mm=1e3*q)
