"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/WEIRD/success/2023-12-08/Fri_Dec__8_13%3A41%3A03_2023/recordings/MP4/23804457.mp4 | 0–3.183 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Push the open stainless-steel dishwasher door shut. Recording: DROID WEIRD+d5edb57c+2023-12-08-13h-41m-03s
(a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

Room 3 (WEIRD dark office kitchen): dark-grey countertop, honey-wood cabinets, stainless sink, and brushed stainless-steel under-counter dishwasher.
The bottom-hinged dishwasher door starts tilted open ~50 deg downward. Keeping its jaws wide open (0 grasps), the gripper reaches beneath the outer
stainless face of the door (7.5-9.0 s), pushes and swings it smoothly upward ~50 deg until completely flush vertical under the counter (9.5-11.5 s),
and retracts clear above the counter by 13.0 s.

Measurements: pre-fitted room cameras (batch F33, verified via `droid over`). Counter height, dishwasher bay pose, and initial opening angle aligned
against room1, room2, and wrist frames via `camera overlays` and matched to the hand push arc.
Guesses: counterbalanced dishwasher door mass (2.5 kg via `hinge(..., kind='stiff', stiffness=8.8, spring=0.)`), background teal chair.
Not there: interior wire dish racks (retracted inside cavity, clear of hand path) and dishes in the sink.
Physics/view notes: `DOUBTFUL dishwasher_shut: extent kitchen/door swings 38 deg, about 2 by the way of the recorded hand` — verified side-by-side (`dishwasher_shut.png`): the hand pushes the open stainless door smoothly upward from 44.7 deg to 7.0/7.2 deg without grasping it (sliding up the outer face), matching the real closing swing. `HARD TO SEE from outside: hand 0.55` — hand starts near the top edge of the default outside camera framing the under-counter dishwasher.
"""
import numpy as np

from models.scenes.robot_views import TRI, views
from engine.materials import hinge

COUNTER_Z = .160
COUNTER_YAW = -50.0
COUNTER_AT = [.632, .158, COUNTER_Z]

scene = dict(
    title='Push the open stainless dishwasher door shut',
    task='dishwasher_shut',
    exposure=.4,
    arm=dict(hand=('robotiq_hand', dict(grip=.085, full=True, points=.005)), wrist=TRI),
    objects=[
        dict(name='kitchen', model=('dishwasher_kitchen', dict(q0=.78, dw_h=.66, counter_h=.88)),
             at=COUNTER_AT, yaw=COUNTER_YAW, joints=dict(door=hinge(mass=2.5, width=.66, kind='stiff', stiffness=8.8, spring=0.))),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('dishwasher_shut'),
)


def success(r):
    q = r.angle('kitchen/door')
    return dict(
        shut=q < 8.0,
        was_open=r.angle('kitchen/door', 0) > 35.0,
        still=abs(q - r.angle('kitchen/door', -min(50, len(r.states)))) < 1.5,
        hand_clear=np.linalg.norm(r.points('kitchen/door') - r.frame('hand')[1], axis=1).min() > .05,
        angle_deg=round(float(q), 1),
    )

# things.py: dishwasher_kitchen | dishwasher door | kitchen | face
