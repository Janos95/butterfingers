"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IPRL/success/2023-11-24/Fri_Nov_24_21%3A20%3A19_2023/recordings/MP4/27432424.mp4 | 0–4.933 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the second drawer of a tall oak chest open with one finger behind its front board. Recording: DROID IPRL+89b42cd2+2023-11-24-21h-20m-19s (a person teleoperates a Franka, CC-BY 4.0).

The chest of chest_drawer_shut, three minutes earlier; there the third drawer is pushed shut, here the second one from the top stands 6 cm open and is pulled. The chest has no handles: the open hand comes from
above, one finger goes down behind the front board (7.5 to 8 s) and draws the drawer out to 34 cm (8.5 to 13 s), then the hand rises.
Measured: seventeen corners of the drawer (start and end) and of the fronts around it, clicked in both room cameras; one fit of the chest's place, 1 to 4 pixels off: 64 mm open at the start, 344 mm at the end.
Guesses: the drawer's weight with the clothes (6 kg), its runners (engine/materials.py), how high the clothes lie (they are one fixed heap below the edge), the depth of the chest, all behind it. Tuned: nothing.
The Franka's path is ours, not the recorded one, which only hooked: it closes on the front board of the drawer from above (fitting the path again would overwrite it).
"""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import slide

CHEST, YAW = [.8080, -.0603, .0037], -.162

scene = dict(
    title='Pull the second drawer from the top of the wooden chest wide open', task='second_drawer_open', exposure=.25, arm=dict(arm(), hand=('robotiq_hand', dict(full=True, points=.005))), real={'chest/drawer': .280},
    objects=[
        dict(name='chest', model='oak_chest', at=CHEST, yaw=YAW, joints={'drawer': slide(6., 'runner', q0=.064)}),
        dict(name='room', model='closet_room', at=CHEST, yaw=YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('second_drawer_open'),
)


def success(r):
    q = r.angle('chest/drawer')
    return dict(open=q > .27, still=abs(q-r.angle('chest/drawer', -min(30, len(r.states)))) < .002, was_shut=r.angle('chest/drawer', 0) < .10, open_cm=100*q)
