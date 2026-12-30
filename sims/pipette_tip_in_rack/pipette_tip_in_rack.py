"""Source: https://rh20t.github.io/ (dataset) | 0.1–47.4 s | Licence: CC BY-SA 4.0

Pick up the small clear pipette tip that lies beside the blue rack and stand it in a free hole of the rack. A Flexiv arm did it.

Recording: RH20T (Fang and others), task_0202_user_0007_scene_0002_cfg_0002 (port robot-lev/rh20t_cfg2, episode 1415); scenes 1 to 5 of RH20T are CC BY-SA 4.0.
Measured in single frames of the wrist and the outside camera, scale from the 9 mm pitch of a 96-hole rack: plate 79 x 118 mm, holes 4.0 to 4.2 mm, collar of the tip 5.4 mm, tip 31 mm long, its point 26 mm
from the box and towards the middle of its long side; four tips stand in the holes named below. The box is turned by 23 degrees against the arm. Guesses: height of the box 40 mm (+-4), collar 4.5 mm high,
weights (tip .15 g, box with lid 90 g), friction, the plate's thickness (2 mm).
Play: the point (.9 mm) may be 1.6 mm off the hole's middle; hidden: the hand covers the hole in both pictures, and the wrist sees the plate edge-on.
Stand-ins: the tip's wall is about 1 mm (really .5) and its bore ends after 12 mm; the lid is stiff on the box. THE PATH IS OURS.
"""
import numpy as np

from engine.compile import mat_quat
from engine.materials import loose

PITCH, TOP = .009, .040                                  # as in models/pipette_rack.py
RACK, YAW = np.array([.560, .010]), 67.
FULL = dict(tip_1=(5, 1), tip_2=(7, 2), tip_3=(4, 9), tip_4=(1, 9))      # column (0 beside the lid), row (0 far from the robot)


def on_rack(x, y, z=0.):
    a = np.radians(YAW)
    return [float(RACK[0]+np.cos(a)*x-np.sin(a)*y), float(RACK[1]+np.sin(a)*x+np.cos(a)*y), z]


def hole(col, row):
    return (3.5-col)*PITCH, (row-5.5)*PITCH


A, B = np.radians(YAW), np.arcsin((.0027-.00045)/.0306)   # it lies on the collar and the point
up = np.array([-np.cos(A)*np.cos(B), -np.sin(A)*np.cos(B), np.sin(B)])   # from the point to the collar
side = np.array([-np.sin(A), np.cos(A), 0])
TIP = dict(model='pipette_tip', **loose('plastic', .0040))
scene = dict(
    title='Pick up the small clear pipette tip that lies on the table beside the blue rack and stand it, point down, in a free hole of the rack', task='pipette_tip_in_rack', start_over='path first', exposure=.4, clearance=1.6,
    objects=[
        dict(name='tip', at=on_rack(-.0915, .003, .0027/np.cos(B)-.0041*np.sin(B)+.0002), quat=mat_quat(np.column_stack([np.cross(side, up), side, up])).tolist(), **TIP),
        *(dict(name=n, at=on_rack(*hole(*h), TOP+.0001), yaw=YAW, **TIP) for n, h in FULL.items()),
        dict(name='rack', model='tip_rack', at=on_rack(0, 0, .0001), yaw=YAW, **loose('plastic', .09)),
        dict(name='table', model='marble_table', at=[0, 0, 0]),
        dict(name='room', model='pipette_room', at=[0, 0, 0]),
    ],
    views=[dict(eye=(1.15, -.05, .52), target=(.54, -.02, .02), fov=30), dict(eye=(.35, -.50, .30), target=(.54, -.02, .02), fov=35)],
)


def success(r):
    def stands(n):                                       # in which hole (whole numbers), or None: collar on the plate, axis upright
        x, y, z = r.local(r.track(n)[-1][:3], 'rack')
        c, w = 3.5-x/PITCH, 5.5+y/PITCH
        k = round(float(c)), round(float(w))
        return k if 0 <= k[0] < 8 and 0 <= k[1] < 12 and np.hypot(c-k[0], w-k[1])*PITCH < .0025 and abs(z-TOP) < .003 and r.tilt(n) < 20 else None
    return dict(in_a_hole=stands('tip') is not None, others_stay=all(stands(n) is not None for n in FULL), rack_stands=r.tilt('rack') < 5, still=r.speed('tip') < .03,
                released=np.linalg.norm(r.points('tip', 'hand'), axis=1).min() > .02, high_mm=1e3*(r.points('tip', 'rack')[:, 2].max()-TOP))
