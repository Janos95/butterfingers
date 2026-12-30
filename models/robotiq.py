"""Robotiq 2F-85: the shapes and the finger linkage, for models/robot.py, engine/franka.py. Only numpy.

The maker's CAD (ros-industrial/robotiq, BSD; robosuite 1.4.1 ships the copies used here) is closed already. models/robotiq/*.npz are those meshes
in metres:   python -m tools.models.robotiq ROBOSUITE_ASSETS
Own frame of the gripper: z along the fingers, they close along y; its base stands on an 11 mm coupling on the arm's flange.
"""
from pathlib import Path
import struct
import sys

import numpy as np

MESHES = Path(__file__).parent/'robotiq'
KNUCKLE, INNER = np.array([.0306011, .054904]), np.array([.0127, .06142])        # hinges in the palm: y, z
ARM = np.array([.0376, .043])                            # from the outer hinge to the fingertip's, jaws open
PAD = .0255203, .031                                     # the pad's face and middle, from the fingertip's hinge
COUPLING = .011                                          # flange -> the gripper's own origin
SHUT = float(np.arctan2(ARM[0], ARM[1])+np.arcsin((KNUCKLE[0]-PAD[0])/np.hypot(*ARM)))      # hinge angle at which the pads meet


def turned(a):
    """The vector to the fingertip's hinge after the finger has turned by a; the fingertip itself stays upright."""
    a = np.asarray(a, float)
    return np.stack([ARM[0]*np.cos(a)-ARM[1]*np.sin(a), ARM[1]*np.cos(a)+ARM[0]*np.sin(a)], -1)


def angle(grip):
    """Recorded gripper_position, 0 open to 1 shut, counts the motor's turns, which the fingers follow evenly."""
    return np.asarray(grip, float)*SHUT


def spread(a):
    """Distance between the pads, and how far their middle lies in front of the gripper's origin."""
    v = turned(a)
    return 2*(KNUCKLE[0]+v[..., 0]-PAD[0]), KNUCKLE[1]+v[..., 1]+PAD[1]


def width(grip):
    return np.maximum(spread(angle(grip))[0], 0)


OPEN = float(width(0))
SHOWN = float(spread(SHUT)[1])                           # pads shut
TOOL = np.eye(4)                                         # last joint -> hand frame: between the pads where they meet, jaws along x, fingers along -z
TOOL[:3, :3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]
TOOL[:3, 3] = 0, 0, .107+COUPLING+SHOWN


def move(p, turn=0., flip=False):
    """Pose in the hand frame of a part at p = (y, z) of the gripper, turned about x by `turn` (towards the middle), for the finger at +y or, flipped, -y."""
    c, s = np.cos(turn), np.sin(turn)
    m = np.eye(4)
    m[:3, :3], m[1:3, 3] = [[1, 0, 0], [0, c, -s], [0, s, c]], p
    if flip:
        m = np.diag([-1., -1, 1, 1]) @ m
    hand = np.eye(4)                                     # gripper -> hand
    hand[:3, :3], hand[:3, 3] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]], (0, 0, SHOWN)
    return hand @ m


def linkage(a):
    """Poses of all parts in the hand frame at finger angle a, as they really are."""
    out = dict(base=move((0, 0)), coupling=move((0, -COUPLING+.007)))
    for side, flip in (('L', True), ('R', False)):
        out[side+'outer_knuckle'] = move(KNUCKLE, a, flip)
        out[side+'outer_finger'] = move(KNUCKLE+np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ [.0315, -.0041], a, flip)
        out[side+'inner_knuckle'] = move(INNER, a, flip)
        out[side+'inner_finger'] = out[side+'pad'] = move(KNUCKLE+turned(a), 0, flip)
    return out


if __name__ == '__main__':
    d = Path(sys.argv[1])/'grippers/meshes/robotiq_85_gripper'
    MESHES.mkdir(exist_ok=True)
    for name, file in dict(base='robotiq_arg2f_85_base_link', coupling='robotiq_gripper_coupling_vis', **{n: f'robotiq_arg2f_85_{n}_vis' for n in
                           ('outer_knuckle', 'outer_finger', 'inner_knuckle', 'inner_finger', 'pad')}).items():
        raw = (d/f'{file}.stl').read_bytes()
        v = np.frombuffer(raw, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), struct.unpack('<I', raw[80:84])[0], 84)['v'].astype(float)
        v = v*(1 if name == 'base' else 1e-3)
        _, first, tri = np.unique(np.rint(v.reshape(-1, 3)/2e-6).astype(int), axis=0, return_index=True, return_inverse=True)
        np.savez_compressed(MESHES/f'{name}.npz', pos=v.reshape(-1, 3)[first].astype(np.float32), tri=tri.reshape(-1, 3).astype(np.int32))
        print(name, len(v), 'triangles')
