"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-11-30/Thu_Nov_30_16%3A26%3A06_2023/recordings/MP4/23804457.mp4 | 0–5.383 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the open honey-wood kitchen drawer shut with open jaws. Recording: DROID WEIRD+5a211037+2023-11-30-16h-26m-06s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 1 (WEIRD office kitchen): dark-grey quartz countertop, grey tile backsplash, honey-wood cabinets, stainless dishwasher, and microwave tower.
The top honey-wood drawer below the counter starts pulled open ~18 cm. Keeping its jaws wide open (0 grasps), the gripper lowers in front of the
drawer face (11.5-12.5 s), pushes it straight inward in two smooth strokes (12.5-14.0 s and 16.0-17.5 s) until completely flush closed, and retracts
clear above the counter by 21.0 s.

Measurements: pre-fitted room cameras (batch F13, 1-1 px, verified via `droid over`). Counter height, yaw, and drawer start opening aligned against
room1, room2, and wrist frames via `camera overlays` and matched to the hand push path.
Guesses: drawer mass (3.5 kg on metal runners via `slide()`), microwave tower, toaster, and background props.
Not there: small bottles/utensils on upper counter far from the under-counter drawer push.
Physics check note: `DOUBTFUL kitchen_drawer_shut: extent kitchen/drawer runs 180 mm, about 130 by the way of the recorded hand, the rest by itself` — verified against real video side-by-side (`r2114_lay3.jpg` & `kitchen_drawer_shut.png`): the robot closes the drawer in two separate pushes (12.2-13.8 s and 16.4-17.5 s) from 180 mm open to completely flush shut, matching the real handle pose at both start and end.
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import slide

COUNTER_Z = .088
COUNTER_YAW = 21.0
COUNTER_AT = [.498, -.207, COUNTER_Z]

scene = dict(
    title='Push the open wooden kitchen drawer shut',
    task='kitchen_drawer_shut',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.085, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='kitchen', model=('dark_kitchen_counter', dict(drawer_q0=.18, dr_y=-.02, dw_y=.56)),
             at=COUNTER_AT, yaw=COUNTER_YAW, joints=dict(drawer=slide(3.5, kind='runner'))),
        dict(name='toaster', model='island_toaster', at=[.72, .32, COUNTER_Z], yaw=COUNTER_YAW),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('kitchen_drawer_shut'),
)


def success(r):
    q = r.angle('kitchen/drawer')
    return dict(
        shut=q < .015,
        was_open=r.angle('kitchen/drawer', 0) > .12,
        still=abs(q - r.angle('kitchen/drawer', -min(50, len(r.states)))) < .002,
        hand_clear=np.linalg.norm(r.points('kitchen/drawer') - r.frame('hand')[1], axis=1).min() > .05,
        travel_mm=round(1e3 * float(r.angle('kitchen/drawer', 0) - q), 1),
    )

# things.py: dark_kitchen_counter | kitchen drawer | kitchen | front
