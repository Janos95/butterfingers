"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-05-23/Tue_May_23_11%3A40%3A39_2023/recordings/MP4/23404442.mp4 | 0–3 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Close the white metal fire department valve cabinet door in the hallway. Recording: DROID IRIS+7dfa2da3+2023-05-23-11h-40m-39s (a person teleoperates a Franka, CC-BY 4.0).

The right-hinged white metal door ('FIRE DEPT. VALVE') starts wide open (~84 deg). The arm moves behind the open door, closes its jaws at 4.3-5.1 s, and pushes
the door smoothly shut from 5.2 to 11.5 s until nearly flush (~3.5 deg), then backs away (11.6-12.8 s). Both room cameras are fitted to <1 px; the hinge axis and inner/outer box corners triangulated within 1-4 mm. The arm's cart leans ~1.5 deg (slope 0.0258, -0.0034),
removed by base(). Measured door: 650x650x14 mm, start angle 84 deg, end angle 3.5 deg (real travel ~80.5 deg). Guesses: door mass 2.5 kg with plain furniture
hinge from engine.materials, hallway depth and bench. Note: retarget places the Franka pedestal at [0.787, -0.395, 0.281], where the visual pedestal overlaps the
open door at start because retarget's blocked() checks fixed geometry only (replay overlap is 0.03 mm, 32/32 steady at 3 mm, sunk fine).
"""
import numpy as np

from engine.compile import mat_quat
from models.scenes.robot_views import IRIS, arm, base, views
from engine.materials import hinge

LEAN = base('valve_door_close')[0]
HINGE = [.9796, -.3509, .0142]
YAW = -85.84
HAND = dict(arm(wrist=IRIS), hand=('robotiq_hand', dict(grip=0., full=True)))

scene = dict(
    title='Close the fire department valve door',
    task='valve_door_close',
    exposure=.0,
    arm=HAND,
    real={'valve/door': 80.},
    objects=[
        dict(name='valve', model='valve_box', at=HINGE, yaw=YAW,
             joints={'door': hinge(mass=2.5, width=.65, kind='plain', angle=84.)}),
        dict(name='hall', model='valve_hall', at=HINGE, yaw=YAW),
        dict(name='stand', model='lab_stand', at=[0, 0, 0], quat=mat_quat(LEAN).tolist()),
    ],
    views=views('valve_door_close'),
)


def success(r):
    q = r.angle('valve/door')
    return dict(
        shut=q < 6.,
        still=abs(q - r.angle('valve/door', -min(30, len(r.states)))) < 1.5,
        hand_clear=np.linalg.norm(r.points('valve/door') - r.frame('hand')[1], axis=1).min() > .03,
        closed_deg=r.angle('valve/door', 0) - q,
    )
