"""Source: https://huggingface.co/datasets/lerobot/abc_130k_v3_val/resolve/main/videos/observation.images.top/chunk-000/file-044.mp4#t=1125,1153 | 1125–1153 s | Licence: Apache 2.0

XDOF, ABC-130k, top view. First two pries after the handoff. Assume an A4
opening from the proportions. The small bright tabs and screwdriver tip are
barely resolved. Sizes, lip bend, materials, mass and torque are estimates.
Model the local plastic fold as a friction hinge (about 1 N at the lip).
Pick the driver up off the backing in place of the handoff. The second
gripper steadies the frame in the recording. Here it rests freely on the table.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from engine.materials import loose
from tools.run import path


def pose(which, x, z):
    yaw = 90 if which else 0
    base = np.array([-.031, -.148, .012]) if which else np.array([-.105, -.055, .012])
    R = Rotation.from_euler('ZY', [yaw, -13], degrees=True).as_matrix()
    return base + np.array([0 if which else x, x if which else 0, z])*.001 + .090*R[:, 0], R


START = np.array([.025, -.055, .0231])
scene = dict(
    title='Pick up the screwdriver and use it to pry up two brass tabs on the picture frame. Bend the lower tab on the left edge and the tab on the near short edge upright, then draw the tool clear.',
    task='pry_frame_tab', exposure=.6,
    objects=[
        dict(name='driver', model='frame_driver', at=START.tolist(),
             **loose('rubber', .040)),
        dict(name='frame', model='frame_with_tabs', at=[0, 0, 0], **loose('wood', .78),
             joints={name: dict(mass=.00046, friction=.012, damping=.00016, mu=.4)
                     for name in ('left', 'right', 'near', 'far', 'upper_left', 'upper_right')}),
        dict(name='back', model='frame_back', at=[0, 0, .008], **loose('wood', .18)),
        dict(name='table', model='table', at=[0, 0, 0]),
        dict(name='room', model='room', at=[0, 0, 0])],
    views=[dict(eye=(.035, -.37, .53), target=(0, 0, .016), fov=39),
           dict(eye=(-.30, -.39, .26), target=(-.045, -.087, .018), fov=32)])


def demo():
    flat = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    keys = [(0, START+[0, 0, .095], flat, .050),
            (.72, START, flat, .050),
            (.95, START, flat, .050),
            (1.35, START, flat, .018),
            (1.57, START, flat, .018),
            (1.96, START+[0, 0, .038], flat, .018)]
    for k in range(2):
        for t, x, z in [(0, 42, 38), (.3, 42, 38), (.94, 23, 1.1), (1.2, 19, 1.1),
                        (1.65, 7, 1.1), (1.96, 5, 5), (2.32, 1, 10), (2.68, -3, 11),
                        (3.08, -3, 26), (3.52, 25, 50)]:
            p, R = pose(k, x, z)
            keys.append((2.4+t+5*k, p, R[:, [1, 0, 2]] * [1, -1, 1], .018))
    return path(keys)


def success(r):
    left, near = (r.angle('frame/'+name) for name in ('left', 'near'))
    tip = r.points('driver', 'frame')
    return dict(left_up=left > 80, near_up=near > 80, clear=tip[:, 2].min() > .032,
                flat=r.tilt('frame') < 5, left_deg=left, near_deg=near)
