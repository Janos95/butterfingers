"""Source: https://huggingface.co/datasets/flex-pi/self_repair_gripper_bc (dataset) | 21.5–38.4 s | Licence: CC BY 4.0

Take the black screw out of the green ring and put it into the screw hole of the white gripper finger. A robot repaired its other hand that way.

Recording: Flex-pi self_repair_gripper_bc, episode_000003, 21.5 to 38.4 s (CC BY 4.0). World: on the table below the hole's mouth, x towards the ring's middle.

Measured with the wrist cameras' own depth and intrinsics (+-1 mm; places on the table +-4 mm): ring 86 across, 37 inside, 18.3 high, holes 9.3 and 5.6; screw head 8.5 to 9 across and 5 high, shaft 4.9, so M5; it stands 9 mm out of
the ring, so 20 long on a 2.5 mm floor; the finger's hole 9.1 wide and 5 deep, then an orange floor; its mouth 178 mm over the table. At the end of the film the head stands just on the white face: the tip then rests where the
thread begins (a screwdriver does the rest). So the bore is 20 deep from the face and as a guess 5.5 wide, the usual clearance for M5: .3 mm to spare on either side. It cannot be seen past the hand while the screw goes in.
The other robot hand held still in the film (gravity by its joint angles: level, 3 degrees of roll); here it stands on a post. Its outline is and so are weights and friction.
Stand-ins: thread of the screw as a smooth cylinder; the orange fingertips bend in reality and are stiff here (nobody needs to touch them).
THE PATH IS OURS, found with the Franka: grip at the head, across the direction in which the screw leans, so that the jaws straighten it; upright over the hole, down, let go.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

YAW, ROLL, HOLE = np.radians(-23.4), np.radians(3.5), .178      # how the finger stands: its direction, its lean towards the other finger, height of the hole's mouth
RING, TURN = (.188, 0.), 55.5
c, s = np.cos(YAW), np.sin(YAW)
FINGER = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) @ np.array([[1, 0, 0], [0, np.cos(ROLL), -np.sin(ROLL)], [0, np.sin(ROLL), np.cos(ROLL)]])
a = np.radians(TURN-85)
SCREW = np.array([RING[0]+.0280*np.cos(a), RING[1]+.0280*np.sin(a)])      # its hole's middle
D, LEAN = np.array([.43, .90, 0]), np.radians(14.)        # it leans in its wide hole towards the finger's outer side, as in the left wrist picture
AXIS = np.array([*D[:2]/np.hypot(*D[:2])*np.sin(LEAN), np.cos(LEAN)])
FOOT = np.array([*(SCREW-.00185*D[:2]/np.hypot(*D[:2])), .0025+.00185*np.sin(LEAN)+.0002])
S = np.cross([0, 1., 0], AXIS); S /= np.linalg.norm(S)

scene = dict(
    title='Take the small black screw out of the green ring and put it into the empty screw hole in the white gripper finger, all the way down to its head', task='screw_in_finger', exposure=.5,
    objects=[
        dict(name='screw', model='finger_screw', at=(FOOT+.020*AXIS).tolist(), quat=mat_quat(np.stack([S, np.cross(AXIS, S), AXIS], 1)).tolist(), **loose('metal', .0048)),
        dict(name='ring', model='green_ring', at=[*RING, .0001], yaw=TURN, **loose('plastic', .070)),
        dict(name='finger', model='robot_hand', at=[0, 0, HOLE], quat=mat_quat(FINGER).tolist()),
        dict(name='table', model='gripper_table', at=[.1, 0, 0]),
        dict(name='room', model=('piggy_room', dict(ground=-.75)), at=[0, 0, 0]),
    ],
    views=[dict(eye=(.45, .30, .45), target=(.08, 0, .10), fov=45), dict(eye=(.05, .12, .30), target=(0, 0, .17), fov=40), dict(eye=(.36, .1, .16), target=(.2, 0, .02), fov=40)],
)


def success(r):
    R, p = r.frame('screw')
    p = r.local(p, 'finger')                             # middle of the head's underside, seen from the hole's mouth
    F, _ = r.frame('finger')
    lean = np.degrees(np.arccos(np.clip(R[:, 2] @ F[:, 2], -1, 1)))
    # The tip stands on the start of the thread when the underside of the head is level with the white face, as at the end of the film; one that is not in the lower bore stands 15 mm higher.
    return dict(in_the_hole=np.hypot(p[0], p[1]) < .0015 and -.002 < p[2] < .002, straight=lean < 4, still=r.speed('screw') < .02, released=np.linalg.norm(r.points('screw', 'hand'), axis=1).min() > .02,
                off_mm=1e3*np.hypot(p[0], p[1]), high_mm=1e3*p[2], lean=lean)
