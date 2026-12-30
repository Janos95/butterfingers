"""Source: https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/resolve/main/chunk-0012/part-0000/videos/observation.images.head_main/chunk-000/file-000.mp4#t=104.800,118.000 | 104.800–118.000 s | Licence: CC BY 4.0

Put the hand shower back into its hole in the rim of the bathtub. Recording: hifi4_place_the_bathtub_showerhead_back__0012_4 (glove, right hand); the same tub and room as shower_pull_out.

The hand holds the black stick shower at the start, .55 m above the rim, 37 mm below its top and tilted by 28 degrees, its hose sagging over the front of the tub. It carries it over the hole (4 s), feeds the hose in ahead
of it, lets the foot down on the rim (8.5 s) and leaves. The hose goes in by its own weight: a bow of it hangs in the hollow front of the tub.

Measured, both wrist videos fitted together: rim .873 m below the head camera; shower 183 mm from the rim to its top, foot 28 mm, top 26 mm thick; the hose's nut 16 mm thick, 11.6 mm at its end, 18 mm long, in a hole of 20 mm: 2 mm of
play all round, 4 mm at the nut's end; hose 10 mm; spout, three knobs, the gel bottle .45 m to the right and the blue tube .24 m to the left, all on the rim.
Fitted to the video: friction of the hose .35. With it the sag stays while it goes over the edge (video: to 4 s) and slides in as soon as the shower is straight above the hole (from 4.5 s), as in the video; at .25 there is no sag.
Guessed: the masses, the hose's length (1.5 m, usual) and stiffness.

Different from the video: the pads hold the shower 4 mm behind their middle, not 14 to 24 as in the glove, because the Franka's jaws are shallower. The path is one of ours (`demo`), which
turns the shower upright first. The recorded path, unchanged, passes with the glove hand (foot 1.6 mm beside, 2.4 degrees at the end; while it is let down it leans 12 to 13 degrees, in the video 3 to 7); with the hard jaws of our
gripper the shower gets into the hole too, but stays leaning by 19.5 degrees.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose
from tools.run import SIMS, path

YAW, SOCKET, FLOOR = 16.1, np.array([.1312, .1587]), -.6003              # the tub's front rim runs along YAW; everything on it is counted from the hole of the shower
a = np.radians(YAW)
turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
tub = lambda x, y, z=0.: (np.array([*SOCKET, 0])+turn @ [x, y, z]).tolist()
LENGTH, SEAT = .177, .006                                                # the shower; the height of its foot above the rim's mesh when it stands in the hole
hand = np.load(SIMS/'shower_in_rim/shower_in_rim.npz')['initial_hand']
R = quat_mat(hand[3:7])
up, right = np.array([-0.0140, 0.9254, 0.3786]), np.array([0.998, 0.034, -0.046])      # how the shower rests in the closed hand, with the hose hanging from it: measured after 14 s of rest
up /= np.linalg.norm(up)
right -= right @ up*up
right /= np.linalg.norm(right)
stand = R @ np.stack([right, np.cross(up, right), up], 1)
foot = hand[:3]+R @ [0.00159, -0.13095, -0.04905]                          # held 37 mm below its top
hose = [(0.282, 0.213, -0.054), (0.283, 0.213, -0.082), (0.284, 0.213, -0.110), (0.285, 0.214, -0.138), (0.286, 0.214, -0.166), (0.288, 0.214, -0.193), (0.289, 0.215, -0.221), (0.291, 0.215, -0.249), (0.292, 0.216, -0.277), (0.293, 0.216, -0.305), (0.294, 0.216, -0.333), (0.293, 0.216, -0.361), (0.290, 0.215, -0.388), (0.284, 0.214, -0.416), (0.274, 0.211, -0.441), (0.258, 0.206, -0.463), (0.237, 0.200, -0.480), (0.212, 0.193, -0.487), (0.186, 0.186, -0.484), (0.162, 0.179, -0.471), (0.144, 0.174, -0.452), (0.131, 0.170, -0.427), (0.124, 0.168, -0.400), (0.120, 0.167, -0.373), (0.119, 0.167, -0.345), (0.119, 0.167, -0.317), (0.119, 0.167, -0.289), (0.121, 0.167, -0.261), (0.122, 0.167, -0.233), (0.124, 0.168, -0.205), (0.126, 0.168, -0.177), (0.127, 0.168, -0.149), (0.128, 0.168, -0.122), (0.130, 0.168, -0.094), (0.131, 0.167, -0.068), (0.131, 0.165, -0.040), (0.131, 0.161, -0.014), (0.129, 0.152, 0.012), (0.125, 0.136, 0.034), (0.120, 0.117, 0.054), (0.115, 0.098, 0.073), (0.110, 0.078, 0.092), (0.105, 0.059, 0.112), (0.100, 0.040, 0.132), (0.095, 0.022, 0.153), (0.090, 0.004, 0.174), (0.086, -0.012, 0.196), (0.081, -0.029, 0.218), (0.077, -0.045, 0.240), (0.073, -0.060, 0.263), (0.069, -0.075, 0.287), (0.065, -0.089, 0.310), (0.062, -0.103, 0.334), (0.061, -0.116, 0.359), (0.062, -0.128, 0.384)]                        # 1.5 m, as it hangs after 14 s of rest: out of the wall of the tub, down to a bow, up through the hole, over the edge and up to the shower

scene = dict(
    title='Put the hand shower back into its hole in the rim of the bathtub, so that it stands upright in it', task='hifi4_place_the_bathtub_showerhead_back__0012_4', exposure=1.7, holding=.0282,
    objects=[
        dict(name='shower', model='rim_shower', at=foot.tolist(), quat=mat_quat(stand).tolist(), **loose('plastic', .16)),
        dict(name='gel', model='bath_gel', at=tub(.447, -.002, .0003), yaw=YAW, **loose('plastic', .35)),
        dict(name='tube', model='blue_tube', at=tub(-.24, -.004, .0003), yaw=YAW+5, **loose('plastic', .12)),
        dict(name='tub', model=('shower_tub', dict(fittings=(.1087, .1939, .2839, .3748), knobs=(.070, .070, .061), spout=(1.08, .032), turn=2.)), at=tub(0, 0, 0), yaw=YAW),
        dict(name='carton', model='carton', at=tub(1.35, 1.25, FLOOR), yaw=60),
        dict(name='big_carton', model=('carton', dict(size=(.75, .60, .62))), at=tub(.70, 2.60, FLOOR), yaw=-14),
        dict(name='chair', model=('padded_chair', dict(rgb=(.11, .17, .30))), at=tub(1.35, 1.95, FLOOR), yaw=-60),
        dict(name='green_tub', model='bathtub', at=tub(-.40, 3.3, FLOOR), yaw=75),
        dict(name='cabinet', model='vanity', at=tub(-1.7, 3.5, FLOOR), yaw=0),
        dict(name='chest', model=('cabinet', dict(size=(.62, .50, .72), rgb=(.17, .10, .07))), at=tub(-1.35, .85, FLOOR), yaw=30),
        dict(name='room', model=('blind_room', dict(x0=-3.9, x1=3.2, y0=-2.4, y1=4.9, h=3.1, window=(-.9, 2.4))), at=[.1, -.2, FLOOR], yaw=0),
    ],
    cables=[dict(name='hose', radius=.0050, density=.15, EI=1e-3, friction=.35, step=.014, rgb=(.035, .037, .040),
                 start=dict(to='world', at=tub(.16, .010, -.040), dir=[0, 0, -1]), end=dict(to='shower', at=[0, 0, -.016], dir=[0, 0, -1]), points=hose)],
    views=[dict(eye=(.72, -.55, .75), target=(.10, .10, .15), fov=52), dict(eye=(-.75, -.45, .60), target=(.10, .10, .15), fov=52)],
)


def demo():
    """A path of ours: it holds the shower as the recording does at its start, turns it upright, brings it over the hole, lowers it, lets go and backs away."""
    G, off = stand.T @ R, stand.T @ (hand[:3]-foot)                  # the hand seen from the shower
    way = np.array(tub(0, 0, 0))
    lean = np.cross(stand[:, 2], [0, 0, 1])
    s, c = np.linalg.norm(lean), stand[2, 2]
    k = lean/s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    straight = (np.eye(3)+s*K+(1-c)*K @ K) @ stand                   # the shortest way upright
    at = lambda S, p: (np.asarray(p, float)+S @ off, S @ G)
    above = lambda z: at(straight, way+[0, 0, z])
    back = above(SEAT)[1][:, 2]
    keys = [(0, hand[:3], R, .022), (.3, hand[:3], R, .022), (2.5, *at(straight, foot+[0, 0, .03]), .022), (4.5, *above(.40), .022), (6.5, *above(.12), .022), (10., *above(SEAT+.001), .022), (10.6, *above(SEAT+.001), .022),
            (11.4, *above(SEAT+.001), .050), (11.8, *above(SEAT+.001), .050), (13., above(SEAT)[0]+.12*back, above(SEAT)[1], .050), (14.2, above(SEAT)[0]+.12*back, above(SEAT)[1], .050)]
    return path(keys)


def success(r):
    foot = r.local(r.frame('shower')[1], 'tub')                  # the middle of the shower's foot, seen from the hole
    stands = lambda n: bool(r.tilt(n) < 20 and np.linalg.norm(r.track(n)[-1]-r.track(n)[0]) < .06)
    return dict(in_hole=np.linalg.norm(foot[:2]) < .006 and abs(foot[2]-SEAT) < .004, upright=r.tilt('shower') < 10, still=r.speed('shower') < .02,
                released=np.linalg.norm(r.points('shower', 'hand')*[0, 1, 1], axis=1).min() > .02 or r.states[-1, r.index('hand'), 13] > .034,
                gel_stands=stands('gel'), tube_stands=stands('tube'), foot_mm=1e3*foot[2], beside_mm=1e3*np.linalg.norm(foot[:2]))
