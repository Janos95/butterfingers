"""Source: https://holoassist.github.io/ (dataset) | 44.9–49.2 s | Licence: CDLA-Permissive-2.0

HoloAssist R190-24Oct-Belt, 44.9–49.2 s, CDLA-Permissive-2.0.
Full 896x504 frames sampled at 4 Hz from 44 s. Intersect camera rays
using Video/Pose_sync and intrinsics. Top left of opening in 8–12
(216,1),(409,122),(477,144),(411,88),(420,65) within 3.4 mm. Vertical
plane through it toward left gauge: right edge in 8 and 9 at 433 mm.
Closed door left edge and lock at (408,265),(450,265) in 12, 34 mm
apart, 22 mm bezel. Bow seen on edge ~3 px by 29, pull 136 px.
Door height from 12 and 22. Estimate 90 degrees open and a clockwise
quarter turn, cam and keeper invisible (38 mm cam behind a 6 mm
return, 3 mm clearance), hinge torques unknown. Second key swings on
one axis. Machine internals simplified. Own path, no tracked gripper.
"""
import numpy as np
from engine.materials import hinge

scene = dict(task='belt_hatch_lock', floor=-1.15, exposure=.45,
             title='Close the white belt cabinet door and leave it locked with the key turned fully clockwise. Move the gripper clear of the key.',
             objects=[dict(name='cabinet', model='service_door', at=[0, 0, 0],
                           joints=dict(door=hinge(3.35, .448, friction=.31, damping=.38),
                                       key=hinge(.041, .011, friction=.075, damping=.003),
                                       spare=hinge(.007, .04, friction=.0001, damping=.00015)))],
             views=[dict(eye=(-.82, -.93, .31), target=(-.24, -.16, 0), fov=55),
                    dict(eye=(.31, -.92, .26), target=(-.25, -.12, 0), fov=55)])


def success(r):
    angle, turn = r.angle('cabinet/door'), r.angle('cabinet/key')
    # Cam must sit behind jamb. Its tip at 75 deg has 9 mm overlap.
    cam = r.frame('cabinet/key')
    tip = cam[1]+cam[0] @ np.array([0, .0115, -.038])
    return dict(shut=abs(angle) < .65, locked=turn >= 75 and tip[0] < -.442 and tip[1] > .007,
                still=abs(turn-r.angle('cabinet/key', -30)) < 2 and abs(angle-r.angle('cabinet/door', -30)) < .3,
                released=r.distance('hand', 'cabinet/key') > .07,
                door_deg=angle, key_deg=turn)
