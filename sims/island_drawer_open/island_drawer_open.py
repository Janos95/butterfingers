"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-30/Thu_Nov_30_20%3A53%3A12_2023/recordings/MP4/23804457.mp4 | 0–6.067 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Pull the closed wooden island drawer open by its silver bar handle.
Recording: DROID WEIRD+e604eeed+2023-11-30-20h-53m-12s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).
Room 2 (WEIRD office hall island): long glossy dark-grey island counter with honey-wood lower drawers before tall glass windows.
The top wooden drawer starts completely flush closed.
The gripper descends under the counter overhang, clamps the 14 mm horizontal brushed-silver
U-bar pull at 15.2-15.5 s (recorded held jaw width 15 mm), pulls the drawer smoothly outward ~16 cm (16.5-19.0 s), opens cleanly at 19.2-19.8 s,
and retracts clear by 24.5 s.
Measurements: pre-fitted room cameras (batch F13, 1-1 px, verified via `droid over`).
Island height, yaw, and handle position aligned against
room1, room2, and wrist grasp frames via `camera overlays` and matched to the recorded pull vector.
Guesses: drawer mass (3.5 kg on metal runners via `slide()`).
Not there: small plush toys and bowls resting on top of the island far from the under-counter drawer handle.
THE FRANKA'S PATH IS OURS, not the recorded one (python -m the drawer path island_drawer_open; tools.retarget would overwrite it).
It takes the same bar from the front instead of from above, the jaws over and under it, pulls the drawer as far and lets go.
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import slide

COUNTER_Z = .071
COUNTER_YAW = 71.0
COUNTER_AT = [.554, .098, COUNTER_Z]

scene = dict(
    title='Pull the wooden island drawer open, at least 12 cm',
    task='island_drawer_open',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.015, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='island', model=('island_counter', dict(drawer_q0=0., dr_y=0., length=4.6)),
             at=COUNTER_AT, yaw=COUNTER_YAW, joints=dict(drawer=slide(3.5, kind='runner'))),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('island_drawer_open'),
)


def success(r):
    q = r.angle('island/drawer')
    return dict(
        opened=q > .12,
        was_shut=r.angle('island/drawer', 0) < .01,
        still=abs(q - r.angle('island/drawer', -min(50, len(r.states)))) < .002,
        hand_clear=np.linalg.norm(r.points('island/drawer') - r.frame('hand')[1], axis=1).min() > .05,
        travel_mm=round(1e3 * float(q - r.angle('island/drawer', 0)), 1),
    )

# things.py: island_counter | island drawer | kitchen | handle
