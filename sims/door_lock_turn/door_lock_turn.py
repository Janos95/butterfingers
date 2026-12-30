"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2024-02-13/Tue_Feb_13_17%3A22%3A53_2024/recordings/MP4/20252535.mp4 | 0–1.02 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

A white room door beside a purple wall, a bronze lock above its round knob. The hand shuts on the lock's half-round turning piece, turns it counterclockwise by 108 degrees with a rolling wrist and lets go. The first door lock.

Rebuilt from DROID TRI+52ca9b6a+2024-02-13-17h-22m-53s (CC-BY 4.0): 4.1 s the jaws shut and pull the piece in line with themselves, 4.6 to 6.6 s the hand rolls, 7.0 to 7.6 s it slides off and opens. Ours does the same.
The lock plate's two screws stand still in the video; so only the piece on it turns. The rule asks for 80 of the 108 degrees, the piece at rest and the hand 3 cm away.
Cameras: wrist camera (four frames) and both room cameras fitted together to the lock plate, the turning piece, the knob and the gap between door and frame, 1 to 3 px, the turning piece up to 6 (under 1.5 mm);
the switch on the wall, not used for the fit, comes out within 8 mm from both room cameras. The recording's clocks for arm and camera are 5.8 s apart; the frames' own numbering is right, as the hand's corners show.
Path: recorded, no option needed.
Guessed: how hard the lock turns (a stiff joint, .05 kg), where it stops (the angle it has in the last pictures), the piece's thickness between foot and edge, everything behind the camera. The door stays shut and the knob does not turn;
the hand's cable, the things on the arm's table and the sofa's blankets are left out."""
import numpy as np

from models.scenes.robot_views import arm, views
from engine.materials import hinge

LOCK, YAW = (.6909, -.0471, .2445), 12.2                 # middle of the lock on the door's face, and where the door faces

LENS = [.0316, -.0791, .1366, .00189, .9849, .17287, -.00876], 366.6, 0.   # this recording's wrist camera, fitted with the lock

scene = dict(
    title='Turn the lock above the round door knob counterclockwise by at least 80 degrees', task='door_lock_turn', exposure=.62, real={'door/latch': 108.},
    arm=dict(arm(wrist=LENS), hand=('robotiq_hand', dict(grip=.0080, full=True, points=.005))),
    objects=[
        dict(name='door', model='lock_door', at=list(LOCK), yaw=YAW, joints={'latch': hinge(.05, .026, 'stiff')}),
        dict(name='stand', model=('robot_stand', dict(ground=-.745)), at=[0, 0, 0]),
    ],
    views=views('door_lock_turn'),
)


def success(r):
    q = r.angle('door/latch')
    return dict(turned=80 < q, was_shut=abs(r.angle('door/latch', 0)) < 3, still=abs(q-r.angle('door/latch', -30)) < 1.5, hand_away=r.distance('hand', 'door/latch') > .03, turned_deg=float(q))
