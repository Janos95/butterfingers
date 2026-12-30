"""Source: https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/TRI/success/2023-10-23/Mon_Oct_23_11%3A28%3A00_2023/recordings/MP4/28451778.mp4 | 0.1–6 s (60 fps video, 4× the robot’s speed) | Licence: CC BY 4.0

Fetch a black measuring cup out of an open toaster oven with a fish slice and stand it on a plate. Recording: DROID TRI+52ca9b6a+2023-10-23-11h-28m-00s, 0.1 to 6 s (CC BY 4.0), a person moves a Franka with a Robotiq hand.

In the video the hand takes the slice near the end of its orange handle, pushes the blade over the wire rack under the cup, which the oven's back wall stops, lifts it out on the blade, sets both down on the plate and pulls the slice away. THE PATH IS OURS, by the same steps.
Sizes and places from both room cameras, fitted together on the oven's corners: +-4 % in size (the counter's tiles, 113 mm, come out at 115), +-1 cm in place, the cup's in the dark oven +-2 cm.
Guesses: the blade is nylon, 1 mm thick at its front edge (the least the engine takes), weights (cup 45 g, slice 85 g, plate 600 g), friction, the cup's foot rounded by 1 mm, the wires, what is behind in the oven.
Dial legends, packet graphics, sink and kitchen details away from the work are estimates from the recording.
World: the counter's front edge is y = 0, its top z = 0.
"""
import numpy as np

from engine.compile import mat_quat, quat_mat
from engine.materials import loose

RACK, RISE = .070, 20.                                   # as in models/tile_counter.py and tray_table.py: the rack's height, the climb of the slice's handle
YAW = 43.7                                               # the oven stands across the corner
C, S = np.cos(np.radians(YAW)), np.sin(np.radians(YAW))
world = lambda x, y, z=0.: np.array([C*x-S*y, S*x+C*y+.10, z])        # from the oven's frame
TILT = -19.3                                             # the slice lies on its handle and the blade's heel, the blade up in the air, as in the video
SLICE = 101.9


def lying(yaw=SLICE, tilt=TILT):
    a, b = np.radians([yaw, tilt])
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])@np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])


HEEL = world(.391, -.082, .0016)
CUP = world(.115, .145, RACK+.0002)
PLATE = world(.480, -.270, .0002)
WELL = .0055                                             # the plate's middle above its foot

scene = dict(
    title='Use the orange-handled spatula to stand the black measuring cup from the oven upright in the middle of the white plate without touching the cup with the gripper. Leave the plate in place and the spatula clear of the cup.', task='cup_from_oven_on_slice', exposure=.6,
    objects=[
        dict(name='slice', model='dark_fish_slice', at=HEEL.tolist(), quat=mat_quat(lying()).tolist(), **loose('plastic', .085), dense={'tray_table_neck': 7.8, 'tray_table_orange': 1.1, 'tray_table_nylon': 1.15}),
        dict(name='cup', model='black_measuring_cup', at=CUP.tolist(), yaw=YAW-90+4, **loose('plastic', .045)),
        dict(name='plate', model='white_dinner_plate', at=PLATE.tolist(), **loose('glaze', .60)),
        dict(name='oven', model='tile_white_oven', at=world(0, 0, .0002).tolist(), yaw=YAW),
        dict(name='counter', model='tile_counter', at=[0, 0, 0]),
        dict(name='clutter', model='counter_clutter', at=[0, 0, 0]),
        dict(name='room', model='tile_kitchen', at=[0, .3, 0]),
    ],
    views=[dict(eye=(.95, -.25, .55), target=(.22, .22, .06), fov=52), dict(eye=(.35, -.40, .50), target=(.20, .25, .06), fov=55)],
)


def success(r):
    p = r.points('cup', 'plate')
    foot = p[p[:, 2] < p[:, 2].min()+.004]
    middle = np.linalg.norm(r.frame('cup')[1][:2]-r.frame('plate')[1][:2])
    low = p[:, 2].min()-WELL
    near = np.linalg.norm(r.track('cup')[::4]-r.track('hand')[::4], axis=1).min()
    # no part of the cup was ever between or at the fingers
    c, q = r.states[::4, r.index('cup')], r.states[::4, r.index('hand')]
    body, touched = r.points('cup', 'cup')[::3], False
    for a, b in zip(c, q):
        if np.linalg.norm(a[:3]-b[:3]) < .20:
            x = ((body@quat_mat(a[3:7]).T+a[:3])-b[:3])@quat_mat(b[3:7])
            touched |= bool(((np.abs(x[:, 0]) < .058) & (np.abs(x[:, 1]) < .011) & (x[:, 2] > -.011) & (x[:, 2] < .05)).any() or ((np.abs(x[:, 0]) < .10) & (np.abs(x[:, 1]) < .031) & (x[:, 2] > .05) & (x[:, 2] < .15)).any())
    return dict(on_plate=middle < .050 and -.0015 < low < .0012, upright=r.tilt('cup') < 2.5, plate_stays=np.linalg.norm(r.track('plate')[-1]-r.track('plate')[0]) < .05 and r.tilt('plate') < 3, hand_off=not touched,
                still=max(r.speed('cup'), r.speed('plate')) < .03, middle_mm=1e3*middle, low_mm=1e3*low, foot_points=float(len(foot)), nearest_hand_mm=1e3*near)
