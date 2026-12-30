"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/PennPAL/success/2023-07-07/Fri_Jul__7_20%3A45%3A41_2023/recordings/MP4/25455306.mp4 | 0–5.9 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

DROID PennPAL+acda9df3+2023-07-07-20h-45m-41s, CC BY 4.0.
PennPAL unit by the fridge.
The hand searches for the bar, closes around
it at 17.7 s, pulls about 18 cm and opens at 19.5 s.
Use the whole recording
for replay.
Camera 1 sees the drawer
corners, camera 2 the bar.
The held trajectory sets the runner direction.
Chair position and load estimated.
Loose equipment on the stand omitted.
The Franka path is our own (the drawer path, grip only, --far .18).
Do not
run retarget over it.
It comes straight to the bar with pads turned 60 degrees.
The new path
holds the bar for 99.63% of travel, the recorded replay 54.37%.
The common release text asks for 15 cm.
The Franka finishes 11.4 cm away.
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import GLIDE, loose, slide

NAME = 'bow_handle_drawer_open'
scene = dict(
    title='Pull the partly open wooden drawer at least 15 cm farther out by its silver handle and let go',
    task=NAME, exposure=.25, real={'kitchen/drawer': .18},
    arm=dict(arm(), hand=('robotiq_hand', dict(grip=.008, full=True, points=.005))),
    objects=[
        dict(name='kitchen', model='oak_lab_corner', at=[.595,.247,.087], yaw=69.6,
             joints={'drawer': slide(3., 'bearing', q0=.044)}),
        dict(name='chair', model=('padded_chair', dict(rgb=(.72,.26,.09))),
             at=[.821,-.61,-.7497], yaw=208, **loose('metal', 5.5, glide=GLIDE)),
        dict(name='stand', model=('robot_stand', dict(ground=-.750)), at=[0,0,0]),
    ], views=views(NAME))


def success(r):
    part = 'kitchen/drawer'
    travel = r.angle(part)-r.angle(part, 0)
    return dict(open=travel > .15, still=r.speed(part, last=.3) < .035,
                jaws_open=r.states[-1, r.index('hand'), 13] > .020,
                hand_clear=np.linalg.norm(r.points(part)-r.frame('hand')[1], axis=1).min() > .035,
                pulled_mm=1000*travel)
