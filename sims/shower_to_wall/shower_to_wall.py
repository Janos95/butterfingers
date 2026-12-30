"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0396/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=9568.520,9646.840 | 9568.520–9646.840 s | Licence: CC BY 4.0

Hang the hand shower into the holder on the wall rail. Recording: hifi4_take_down_and_replace_the_showerhead__0396_196 (glove, left hand), its last 7.8 s (from 70.5 s).

The hand holds the chrome shower by its handle, 7 cm behind the groove of its cone, half a metre in front of the wall and .4 m below the holder. It brings the cone above the holder, the hose goes sideways through the holder's
slot (frames 1815 to 1843), the cone slides down into the holder along its axis (to frame 1862) and sits there by its weight; the hand opens and leaves (frame 1880).

The holder is a rigid open cone of clear violet plastic, no spring clip: in the video nothing bends and only the hose passes the slot.

Measured in the wrist video (19 points in 11 frames fitted together with the camera; outlines of the models drawn over six frames lie within 1 to 2 cm, sizes within 1 to 2 mm): rail 632 mm between its brackets, 14 mm thick;
the holder's mouth 272 mm below the upper bracket, 75 mm from the wall, its axis leaning out by 38 degrees; holder 26 mm outside, wall 2.9 mm, 42 mm long, its back 16 mm longer; cone of the shower 22.5 to 17 mm on 26 mm; handle 28 to 32 mm
(the glove reads 31.6 mm), bent by 62 degrees into the head; outlet of the hose, mixer and three soap bottles to 3 cm. The recording leans by 3.8 degrees, measured at the rail.
Guessed: the slot's width (14.4 mm; seen: more than the 13 mm hose), the head's width (92 mm), the masses, the hose's length (1.75 m, usual), weight and stiffness, the room behind the camera.

Different from the video: there the shower is first fetched from the tub, 1.5 m below the holder, too far for a Franka that stands still (reach .86 m); here it begins in the hand on the way up, .44 m below the end.
The slider does not turn on its rail. The end of the cone (17 mm) goes into a mouth of 20.2 mm: 1.6 mm of room on each side (`clearance`). The path is one of ours (`demo`), from the recording's first pose, with the recording's grasp and its hand's direction at the end.
The recorded path, unchanged, fails: on stiff pads the round handle turns in the hand by 15 degrees in the first half second and 23 by 1 s, in the video not at all, and it meets the holder askew. If it did not turn, the
same path would end in the holder (2 mm beside its axis).
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS, path

YAW, RAIL = 124.8, np.array([.0329, .4810, .983])                       # the wall with the rail: x along it, y out of it, z = 0 the rail's upper bracket
a = np.radians(YAW)
turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
wall = lambda *p: (RAIL+turn @ p).tolist()
MOUTH, LEAN = np.array([-.045, .075, -.272]), np.radians(38)             # of the holder, as in models/shower_fittings.py
axis, slot = np.array([0, np.sin(LEAN), np.cos(LEAN)]), np.array([0, np.cos(LEAN), -np.sin(LEAN)])
SEAT = .0110                                                             # the groove of the shower stands so far above the mouth when its cone sits
hung = turn @ np.stack([slot, np.cross(axis, slot), axis], 1)            # the shower as it hangs, face down
groove = RAIL+turn @ (MOUTH+axis*SEAT)
d = np.load(SIMS/'shower_to_wall/shower_to_wall.npz')
G = d['source_goals'][:, 0].astype(float)
S = quat_mat(np.array([0.66515, -0.22485, 0.09629, 0.70552]))       # the shower seen from the hand, as it rests in the closed jaws with the hose hanging from it
grip = -S.T @ [0.01097, 0.07022, -0.00256]                               # the middle of the pads seen from its groove: 7 cm along the handle
R = quat_mat(G[0, 3:7])
stand = R @ S
spot = G[0, :3]-stand @ grip
tip = spot-stand[:, 2]*.026
hose = [(0.043, 0.382, 0.929), (0.042, 0.382, 0.901), (0.042, 0.381, 0.873), (0.041, 0.381, 0.845), (0.040, 0.380, 0.817), (0.038, 0.379, 0.789), (0.037, 0.379, 0.761), (0.036, 0.378, 0.733), (0.035, 0.377, 0.705), (0.034, 0.377, 0.677), (0.032, 0.376, 0.649), (0.031, 0.375, 0.621), (0.030, 0.374, 0.593), (0.028, 0.373, 0.565), (0.027, 0.372, 0.537), (0.025, 0.372, 0.510), (0.024, 0.371, 0.482), (0.022, 0.370, 0.454), (0.021, 0.369, 0.426), (0.019, 0.368, 0.398), (0.017, 0.367, 0.370), (0.015, 0.365, 0.342), (0.013, 0.364, 0.314), (0.011, 0.363, 0.286), (0.009, 0.362, 0.258), (0.007, 0.360, 0.230), (0.004, 0.359, 0.202), (0.002, 0.357, 0.175), (-0.001, 0.355, 0.147), (-0.005, 0.353, 0.119), (-0.009, 0.350, 0.092), (-0.014, 0.347, 0.064), (-0.019, 0.343, 0.037), (-0.027, 0.339, 0.010), (-0.035, 0.333, -0.016), (-0.046, 0.326, -0.040), (-0.060, 0.318, -0.063), (-0.076, 0.307, -0.084), (-0.095, 0.295, -0.100), (-0.116, 0.281, -0.112), (-0.139, 0.267, -0.117), (-0.163, 0.252, -0.116), (-0.186, 0.237, -0.109), (-0.207, 0.224, -0.096), (-0.225, 0.213, -0.078), (-0.240, 0.203, -0.057), (-0.253, 0.195, -0.033), (-0.264, 0.188, -0.008), (-0.272, 0.183, 0.018), (-0.280, 0.178, 0.045), (-0.285, 0.174, 0.072), (-0.290, 0.171, 0.099), (-0.295, 0.169, 0.127), (-0.299, 0.166, 0.154), (-0.302, 0.164, 0.182), (-0.306, 0.162, 0.210), (-0.310, 0.160, 0.237), (-0.314, 0.157, 0.265), (-0.319, 0.155, 0.292), (-0.327, 0.151, 0.319), (-0.337, 0.146, 0.344), (-0.353, 0.138, 0.365), (-0.375, 0.127, 0.376)]

scene = dict(
    title='Hang the hand shower into the holder on the wall rail', task='hifi4_take_down_and_replace_the_showerhead__0396_196', exposure=2.1, holding=.0312, clearance=1.6,
    objects=[
        dict(name='shower', model='curved_shower', at=spot.tolist(), quat=mat_quat(stand).tolist(), **loose('plastic', .22)),
        dict(name='rail', model='shower_rail', at=wall(0, 0, 0), yaw=YAW),
        dict(name='fittings', model='bath_fittings', at=wall(0, 0, 0), yaw=YAW),
        dict(name='room', model='hotel_bath', at=wall(0, 0, 0), yaw=YAW),
    ],
    cables=[dict(name='hose', radius=.0065, density=.25, EI=3e-3, friction=.25, step=.014, rgb=(.62, .62, .58),
                 start=dict(to='world', at=wall(-.087, .048, -.040), dir=[0, 0, -1]), end=dict(to='shower', at=[0, 0, -.024], dir=[0, 0, -1]), points=hose)],
    views=[dict(eye=wall(-.85, .95, .03), target=wall(-.02, .22, -.42), fov=56), dict(eye=wall(.15, 1.25, -.02), target=wall(-.06, .18, -.42), fov=54)],
)


def demo():
    """A path of ours: from the recording's start to the front of the holder, the hose sideways through its slot, the cone down into it, let go, back."""
    def hand(high, front, side=0., lean=0.):                             # where the hand is when the shower's groove is so far above its seat, in front of the axis and along the wall
        c, k = np.cos(np.radians(lean)), np.sin(np.radians(lean))
        S1 = turn @ np.stack([slot*c+axis*k, np.cross(axis, slot), axis*c-slot*k], 1)
        o = groove+turn @ (axis*high+slot*front+np.array([side, 0, 0]))
        return o+S1 @ grip, S1 @ S.T
    out = hand(0, 0)[1][:, 2]                                            # backwards, out of the hand's fingers
    keys = [(0, G[0, :3], R, .024), (.4, G[0, :3], R, .024), (3.4, *hand(.045, .12), .024), (5.2, *hand(.034, .05), .024), (6.6, *hand(.030, 0), .024), (8.6, *hand(.0005, 0), .024), (9., *hand(.0005, 0), .024),
            (9.8, *hand(.0005, 0), .060), (10.2, *hand(.0005, 0), .060), (11.6, hand(0, 0)[0]+.13*out, hand(0, 0)[1], .060), (12.8, hand(0, 0)[0]+.13*out, hand(0, 0)[1], .060)]
    return path(keys)


def success(r):
    q = (r.local(r.frame('shower')[1], 'rail')-MOUTH) @ np.stack([slot, [1, 0, 0], axis], 1)          # the groove seen from the middle of the holder's mouth: to the slot, along the wall, out of the holder
    lean = np.degrees(np.arccos(np.clip(turn @ axis @ r.frame('shower')[0][:, 2], -1, 1)))
    return dict(in_holder=np.linalg.norm(q[:2]) < .004 and .004 < q[2] < .018, along_it=lean < 8, still=r.speed('shower') < .02,
                released=np.linalg.norm(r.points('shower', 'hand')*[0, 1, 1], axis=1).min() > .02 or r.states[-1, r.index('hand'), 13] > .040, out_mm=1e3*q[2], beside_mm=1e3*np.linalg.norm(q[:2]), lean=lean)
