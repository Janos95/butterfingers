"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-12/Mon_Feb_12_15%3A15%3A47_2024/recordings/MP4/28451778.mp4 | 0–3.95 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Open the white room door partway using its brushed-steel lever handle.
Recording: DROID TRI+52ca9b6a+2024-02-12-15h-15m-47s (a person teleoperates a Franka with a Robotiq 2F-85, CC-BY 4.0).

The arm approaches the slightly ajar white interior door (0.0-4.5 s), closes its jaws onto the horizontal brushed-steel
lever handle (4.6-5.4 s, measured width 30.0 mm), pushes the door open along its hinge arc (5.4-8.8 s), releases and
nudges it further open (8.8-10.0 s, total ~22 degrees), then retracts cleanly through 16.6 s.

Measured from the hand swing arc (5.5-8.7 s circle fit: hinge [0.5429, 0.5381], radius 0.7527 m, max error 0.71 mm) and
calibrated room cameras (droid at: start rosette [0.464, -0.258, 0.182], end rosette [0.767, -0.227, 0.192] giving
R = 0.800 / 0.798 m and 22.0 deg total swing; lever tip start [0.431, -0.159, 0.178], end [0.685, -0.163, 0.194]).
Guesses: door mass (8 kg), hinge friction/damping (materials.hinge plain), hallway beyond doorway.
"""
from models.scenes.robot_views import arm, views
from engine.materials import hinge

# At frame 5, vector hinge (0.5429, 0.5381) -> rosette (0.4643, -0.2582) is [-0.0786, -0.7963] (angle -95.64 deg)
# Model door extends along -y (angle -90 deg), so yaw = -5.64 deg aligns door with start pose!
HINGE = [.5429, .5381, .1815]
YAW = -5.64

HAND = dict(arm(), hand=('robotiq_hand', dict(grip=.0300, full=True, points=.005)))

scene = dict(
    title='Open the white door partway',
    task='room_door_open',
    exposure=.25,
    arm=HAND,
    real={'door/door': 22.},
    start_over='path start',
    objects=[
        dict(name='door', model=('white_door', dict(width=.85, height=2.08, thick=.038,
                                                        lever_r=.795, lever_t=.021, lever_h=.016, lever_l=.105)),
             at=HINGE, yaw=YAW, joints={'door': hinge(8., .84, 'plain')}),
        dict(name='stand', model='robot_stand', at=[0, 0, 0]),
    ],
    views=views('room_door_open'),
)


def success(r):
    q = r.angle('door/door')
    q0 = r.angle('door/door', 0)
    opened = q - q0
    return dict(
        opened=opened > 13,                               # real opening ~22 deg; half (~11 deg) fails
        not_over=opened < 60,
        still=abs(q - r.angle('door/door', -min(30, len(r.states)))) < 1.5,
        released=r.distance('hand', 'door/door') > .06,
        opened_deg=float(opened),
    )
